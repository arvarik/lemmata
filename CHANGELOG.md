# Changelog

All notable changes to lemmata are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [0.3.2] - 2026-12-28

Dependency and security updates across Rust crates and embedded Python scripts, checkpoint resume wall-time preservation, and hardened CI.

### Changed
- **Rust & embedded Python dependency updates.** Updated `flate2` to `1.2.0`, `ureq` to `3.6.1` (`ureq-proto` `0.7.3`), `libc` to `0.2.192`, and 23 lockfile entries including security and soundness fixes in `smallvec` (`1.16.7`) and `rustix` (`1.1.7`). Advanced worker `exclude-newer` pins to `2026-12-28` (picking up `pyyaml` `6.0.5` / CVE-2026-142207, `filelock` `4.7.0`, `huggingface-hub` `2.8.0`, and `kernels` `0.19.3`) and bumped `train.py`'s `huggingface-hub` floor to `>=2.8.0`.
- **CI hardening and speedups.** Added `cargo deny` license/source enforcement (`.cargo/deny.toml`), Rust `1.94` MSRV checks, multi-index (`cu126`/`cu129`/`cpu`) Python wheel resolution checks, `.github/*.sh` shellcheck, path-aware change gating, `cargo nextest`, native musl/ARM64 builds, cached PR CUDA builds, single-process Python self-tests, and a dedicated post-merge `macos.yml` workflow.

### Fixed
- **Checkpoint resume wall-time accounting.** Preserved interrupted manifest `wall_time_secs` across checkpoint resumes (`train.py`).
- **macOS clippy cleanliness.** Gated the Linux-only `sha256_hex` import in `tests/aws_provider_mock_test.rs`.

## [0.3.1] - 2026-12-28

Restores automatic crates.io publishing via Trusted Publishing (OIDC) and fixes a flaky AWS mock test race in CI.

### Added
- **Automated crates.io publishing.** `.github/workflows/release.yml` publishes `lemmata` to crates.io via Trusted Publishing (`rust-lang/crates-io-auth-action`) after all release binary, CUDA 12, and GHCR jobs pass.
- **Crate packaging verification in CI.** `Lint, Format & Docs` runs `cargo package --locked` and enforces the 10 MiB crates.io archive limit.

### Fixed
- **Atomic writes in `aws_provider_mock_test`.** `fake_ec2()` now writes `user-data` and instance state files via temporary files and `mv`, fixing a race where the detach/attach recovery test could read an empty `user-data.2` before flush.
- **Crate tarball contents.** Whitelisted `tests/fixtures/bert_tiny.safetensors` in `.gitignore` and excluded `.github/` and `install.sh` in `Cargo.toml` so `cargo package --locked` packages cleanly.

## [0.3.0] - 2026-12-28

Scaling to 1 GB datasets on one GPU with upfront time and cost previews, one offline design across all seven HTML reports and every terminal command, `lemmata serve`, upgraded `climb` and `teacher round` workflows, a shorter path from CSV to a served model, and removal of the v0.1 command names.

### Added
- **`lemmata serve`** serves local or fine-tuned models over `POST /v1/systemone`, `GET /healthz`, and an interactive try-it page at `/`. It binds to `127.0.0.1` by default, requires an environment API key on any non-loopback address, validates `Host` and `Origin`, enforces body-size, timeout, and connection limits, logs no user texts, and needs no async runtime.
- **Offline HTML reports for every workflow** (`--html-out <file>` with opt-in `--html-examples` to embed data rows): `eval`, `compare` (paired and arena), `defer fit`, `climb board`, `dataset doctor`, `finetune run`, and `serve /`. All seven share one CSS/SVG kit, light, dark, and print layouts, 390 px responsive tables, keyboard navigation, strict CSP, and a 2 MB size cap.
- **1 GB training controls and previews.** `finetune run` prints an upfront preview of rows, tokens, steps, estimated hours, and estimated cloud cost before launching, switches ETA to measured throughput after two minutes, supports `--max-train-rows` (count or percentage) and `--max-steps` as part of run identity for `--resume`, adds `--batch-size auto`, runs about 20 fixed-sample validations per run plus a full final validation, and selects default epochs by dataset size unless `--epochs` is passed.
- **Long AWS run support.** `finetune run --provider aws` polls only new bytes of the event log with HTTP byte ranges, supports `--detach` and `lemmata provider aws attach`, applies explicit timeouts to every `aws` CLI call, chooses instance size from dataset size with an explanation, tags resources with a random per-installation owner ID (with `--all-owners` opt-in for `kill --all` and `gc`), and uploads checkpoints via S3 multipart.
- **`climb` probe stage, data variants, and learning curves.** Plans now support a frozen-embedding `probe` stage before GPU fine-tuning, plan-level named `data_variants` sharing held-out `val`, `cal`, and `test` splits with row-level leakage checks, and `--learning-curve` across 10%, 30%, and 100% of training rows.
- **`teacher round` tuning and cloud training.** Added `--epochs`, `--lora-rank`, `--lr`, `--lr-head`, `--provider aws` with cross-round budget enforcement and tamper verification, and sub-quadratic `--diverse` selection.
- **Guided onboarding.** Grouped `lemmata --help` into six task sections, updated `lemmata guide` (`data`, `finetune`, `aws`, `climb`, `serve`), added interactive missing-model download prompts on terminals (and exact commands without a terminal), added `--progress plain` (default without a terminal) and `climb run --progress`, shortened `README.md` to the CSV-to-serve path, and moved reference guides to `docs/`.
- **`calibrate --chunk-strategy`** and `"device"` in `lemmata models list --json`.

### Changed
- **Streaming 1 GB data commands.** `dataset import`, `dataset doctor`, `dataset split`, and `dataset verify` stream row by row across all CPU cores with live progress and bounded memory on 1 GB inputs (including `.gz` and `.zst`), keep official Hugging Face splits separate, and sample label-error checks above 100,000 rows while preserving byte-for-byte split parity.
- **Streaming, batched training (`train.py`).** Rows stay on disk and tokenize per batch, loss and metrics run per batch across all 9 question types, mid-epoch `--resume` neither skips nor repeats rows, and `events.jsonl` plus the live dashboard report per-question metrics and non-overlapping activity times.
- **Fast batched scoring and parallel comparison.** `eval`, `compare`, `classify`, `calibrate`, and `climb` show live progress and use fast batched CUDA inference (`FastModernBert` with verified TF32/F32 precision) and parallel `compare --paired` statistics.
- **One terminal style across every command.** Verdict-first summaries, frameless tables within 80 columns, zero emoji in production output, grouped `!` warnings on stderr, results on stdout, `NO_COLOR` and non-TTY plain output, and copyable `Next:` commands with real file paths and pre-quote sanitization.
- **Correctness and crash safety.** `defer fit` and `conformal eval` deduplicate leakage groups so multiple wordings of one case count once, and output files write atomically via temporary file and rename.

### Removed
- **v0.1 command names:** `download`, `pull`, `test`, `report`, `info`, `inspect`, `experiment`, `ab`, `teacher refresh`, and one-file `conformal --file` mode. Each now exits with code 2 and prints its v0.3 replacement command.
- Removed the unused `comfy-table` dependency.

## [0.2.0] - 2026-12-25

One evaluation engine for the commands that score answers, simpler command and model names, fine-tuning that survives a crash and runs in your own AWS account, `dataset doctor`, prediction sets with a coverage promise, a `climb` that keeps to your bounds and your budget, and broad fixes for silent wrong results, wasted GPU and API spend, and security. Features that did not work on real data are gone.

### Added
- **`finetune run --provider aws`** trains on a GPU instance in your own AWS account, through the `aws` CLI, and verifies the result here. The instance powers itself off after `--max-hours`, `--budget-usd` refuses a launch that could cost more, and a Spot interruption continues from the last checkpoint on a new instance.
- **`lemmata provider aws init|status|ls|logs|attach|kill|gc`** sets up the account and shows, follows, or stops what runs there. `init --no-role` works where you may not create an IAM role.
- **`finetune run` shows its progress live** on stderr: bars on a terminal, and JSON lines anywhere else (`--progress auto|jsonl|none`). The output of `train.py` goes to stderr too, so stdout holds only the result.
- **A training report.** `finetune run` writes `training_report.html` (one file that opens offline) and `training_report.md` beside the artifacts: the loss and validation curves, the metrics before and after training, the hashes of the data, and the settings.
- **A training goes on after a crash or a `kill -9`.** `train.py` saved a checkpoint only when it was asked to stop. Now it also saves one after a validation and at least every 10 minutes (`--save-every-mins`, `--save-every-eval`). A run that was killed and resumed gives the same weights as one that never stopped.
- **A batch that does not fit into the memory of the GPU no longer ends the training.** `train.py` halves it and accumulates the gradients.
- **`finetune run --device mps`** trains on the GPU of an Apple Silicon Mac, and is the default there. Also new for `finetune prepare` and `finetune run`: `--lr-head`, `--metrics-out`, `--tensorboard`, and `--wandb`.
- **`finetune` for decision models of 4B to 27B parameters.** Axolotl trains T-Decision-1 (`--qlora` for 4-bit weights), NVIDIA NeMo AutoModel trains Nemotron 3.5 Decision, and `--trainer-cmd` trains any other `hf:` base. lemmata prepares the data and the config, writes `events.jsonl`, and verifies the result. It cannot run a model that it trained this way yet.
- **`eval --min-macro-f1` and `--max-nll`**, two more CI gates. A gate on a metric that does not apply fails.
- **`eval --predictions-out`** writes every answer with its label and probabilities as JSON lines.
- **`ensemble --fit-weights`** fits on yes/no, score, and multi-label questions too, not only on single-label choice. The lowest probability that counts is now 5e-5, so one confident mistake no longer decides the weights. That gives other weights on a schema with only choice questions too.
- **`teacher label --concurrency N`** and `teacher round --concurrency N`: teacher.py asks for 8 items at a time by default. A rate limit or an outage halves that number for a while, and `Retry-After` counts for every request.
- **`--prices-file prices.json`** gives teacher.py prices for models that its table does not have, or other ones than its list prices.
- **`teacher select --only-flagged`**, `--exclude <queue>`, and `--probe <bundle>`. `teacher round` takes `--only-flagged`, `--conformal`, `--ensemble`, and `--ood` for its selection, `--max-val-acc-drop` and `--max-val-nll-rise` for its gate, and `--audit-cache-dir`, which `teacher label` takes too.
- **Downloads without Python and without the `hf` CLI.** `lemmata models download` fetches models over HTTPS with a built-in client. It continues an interrupted download and checks the SHA-256 of the weights. A model that lemmata cannot run, or one with sharded weights, is refused before its weights are fetched. An update with new weights says to calibrate again. `--dry-run` lists the files and their sizes, `--subfolder` takes a model from a folder of its repo, and `--raw` fetches a model that lemmata cannot run, for another program.
- **`lemmata models search`, `import`, and `push`** search the Hub, copy a model from a folder or from the Hugging Face cache, and publish a fine-tuned model. `push` sends nothing without `--yes`.
- **`--models-dir` and `LEMMATA_MODELS_DIR`** name the directory of the downloaded checkpoints.
- **`lemmata dataset doctor`** finds and repairs flaws in a labelled data set before you split it: bytes that are not UTF-8, broken accents, invisible characters, rows without text, repeated ids, label typos, and scores that count from 1. `--fix --out clean.jsonl` writes a repaired copy, and `doctor_report.json` records every change with its row and the value before and after. The same text with different labels goes to `conflicts.jsonl`, unless `--resolve-conflicts majority|drop|newest` decides. The doctor never changes its input file or a test split.
- **`dataset doctor --find-label-errors -c <model>`** lists labels that are probably wrong in `suspected_mislabels.jsonl`, for choice, yes/no, and score questions. It fits probes on the model's embeddings, and no probe judges a row whose near duplicate it was fitted on. `--drop-label-errors <SCORE>` drops the worst of them from a train split.
- **`dataset doctor --compare-to other.jsonl`** reports how another data set differs from this one: its labels, lengths, embeddings, unknown words, and columns.
- **`dataset doctor` checks agent trajectories:** empty and cut turns, tool results without a call, calls without a result, the share of the tokens that is tool output, the share of the turns with an error, and the number of turns per row. It only reports.
- **Every command reads the same data files:** `.jsonl`, `.ndjson`, `.json`, `.csv`, `.tsv`, `.parquet`, and plain text, and all but Parquet also as `.gz` or `.zst`. Text in Windows-1252 is read with a warning. A cut archive is an error, and so is one that expands to more than 2 GiB.
- **`dataset split --time-col created_at`** splits by time: train gets the earliest rows, and test the latest. Groups and near duplicates stay whole, in the split of their latest row, so train holds nothing from after its cut. The manifest records the cuts, and `dataset verify` checks them.
- **`dataset import` can clean the texts.** `--strip-html` turns HTML into text, `--strip-invisible` takes out zero-width characters, control characters, and terminal codes such as `ESC[31m` as `dataset doctor --fix` does, and `--normalize-nfkc` also writes full-width letters and ligatures as plain ones. Clean the texts that the model reads later in the same way.
- **`dataset import --strict`** also refuses rows whose label columns disagree, when no `--label-map` picks one.
- **`dataset split --strict`** stops at a row or label that cannot be read, and at a split that gets no rows. Without it, both are warnings.
- **`schema infer`** reads every data format too, and directories. **`--llm <provider>:<model>`** lets a language model write the instructions and the criteria from a few texts of each option, within `--max-llm-usd`.
- **`schema optimize -c <model>`** counts with the tokenizer of the model, so the model must be downloaded. The options of a question now share the tokens that the model reads (`head_max_len`), and a short description leaves its room to a long one. It counted words before, and gave each option the same share. When a question cannot fit, a warning says why, and only the descriptions that the model would cut get shorter.
- **`conformal fit`, `conformal eval`, and `conformal predict`.** `fit` writes a profile with the size of the prediction sets for every question, `eval` measures their coverage on other labelled items, and `predict` shows the sets. A profile is refused for another model, calibration, or probe, `eval` refuses the items of the fit, and `fit` those that a fine-tuned model was trained on. `classify --conformal` adds the sets to its answers, and `teacher select --conformal` reads the same file.
- **`teacher label --retry-errors`** and **`teacher round --retry-errors`** ask again for the items whose answer in the journal was an error, including those of earlier rounds.
- teacher.py has the prices of Claude Opus 5.6 and Claude Sonnet 5.6.
- **`taxonomy eval`** measures a labelled file: hierarchical precision, recall, and F1, whole paths, and the accuracy at each depth. A label is a path (`cards/lost_or_stolen`), or one label per level.
- **A taxonomy file is a `--schema`** in every command but `schema optimize`, also in `dataset import`, `split`, `verify`, and `doctor`. Each node is a question of its own, and a row has a label only for the nodes on its path. `split` keeps the leaves in proportion.
- **`finetune prepare` and `finetune run` train a taxonomy.** A row trains the questions on its path. Its labels share its weight, or have the weights that `--taxonomy-depth-weights 2,1` gives each depth.
- **`rank` questions** order the candidates of a row, such as tools or documents, by how well each one fits its text. A label is the right candidate, an order, or a grade per candidate, and `eval` reports NDCG, recall, MRR, and MAP.
- **`span` questions** find labelled parts of a text, as byte offsets, or labelled turns of an agent run. `eval` reports the F1 of exact spans, of characters, and of turns. `dataset import` and `dataset split` clean the text and move the offsets with it.
- **`extract` questions** fill a record from a text: names from a list, yes or no, and parts of the text that must match a pattern or be a number. A field can be `null`, and `eval` reports the exact match of each field and of the whole record. All three types need a model fine-tuned with `--direct-head`, and can stand in one schema with the other types.
- **`"allow_abstain": true` lets a model say that it cannot decide.** A choice with it has the option `abstain`, and its answers have `abstained` and `abstain_prob`. `eval` measures the abstain rate, the accuracy of the decided answers, and the overall selective risk. `defer` sends an abstention to System 2 before its threshold, `classify --escalate-only` lists it, and `teacher select` queues it. `defer fit` and `defer run` report the coverage, the abstain rate, the deferral rate, and the accuracy of the kept items, each on its own.
- **`climb` ranks by the metric that you choose, within bounds.** `climb init --objective macro_f1 --constraint "p95_ms<=45"` writes both into the plan. Besides the metrics of `eval`, the objective can be the weakest slice, the cost of 1,000 correct answers, or the latency. A run that breaks a bound never becomes the champion, and `climb board --pareto` leaves it out.
- **`confirm_fraction` in a climb plan** holds out a share of val that ranks and trains nothing, and judges only the leaders. `climb init` sets it to 0.3 when val has 200 leakage groups or more.
- **`climb run` says whether the champion really beats the best stock model.** It ends with a paired test, whose p-value is multiplied by the number of models that were tried on the same rows.
- **`seeds` in a stage of a climb plan** trains each fine-tune once per seed, and ranks it by the mean. The board shows the spread.
- **`schemas` in a stage of a climb plan** tries other words for the same questions and options, on stock models and on fine-tunes.
- **`climb run --provider aws`** trains the fine-tunes of a stage at the same time on instances in your own AWS account, within one `--budget-usd`. `--max-parallel` and `--pack` say how many and on how many machines, and `--prune-after-epoch` gives up those that fall behind.
- **`climb` keeps the answers of every run** in `runs/climb/preds`. `climb diff` no longer runs the models again. It shows the errors that the second run made with the highest confidence, and the items that it newly gets right.
- **`climb finalize --baseline <run_id>`** names the run that the champion is compared with.
- **`--min-eval-units`** (default 20) and **`--allow-calibration-only-promote`** on `compare --paired` (`experiment`), for the stricter promotion gate below.
- **`--allow-base-mismatch`** loads an adapter on a base it was not trained on. Without it, that is now an error.
- `train.py --self-test-resume` and `--self-test-stale-cleanup`. CI runs every Python self-test on Linux and macOS, audits the packages that `train.py` and `teacher.py` install, and refuses a commit that names a cloud account, key, profile, or bucket.

### Added: more models
- **BERT, RoBERTa, XLM-R, ELECTRA, and DistilBERT run natively.** An NLI model of these families classifies without training. Any other one gets one linear head per question with `finetune run`. Embeddings, probes, and adapters work too: `lemmata models download hf:<org>/<repo>`, then `-c hf:<org>/<repo>`.
- **`minilm-nli`**, the smallest NLI checkpoint: 82M parameters, English, Apache-2.0.
- **Decision models that need the Python code of their authors** run with `--trust-remote-code`: vllm-sr Decision 1.0, Decision 2.0, and d3, NVIDIA Nemotron 3.5 Decision, and vega-U. lemmata refuses them until you allow that code, and runs only the commit that it downloaded. SECURITY.md says what this protects, and what it does not.
- **A model on a server.** `-c 'https://host|model'` asks a server that speaks System One (`POST /v1/systemone`), such as vLLM or Ollama, in `classify`, `eval`, `bench`, `compare`, `calibrate`, `conformal`, `defer`, `ensemble`, `explain`, `taxonomy`, and `climb`. `LEMMATA_REMOTE_API_KEY` holds its API key. Receipts and reports say that nobody checked its weights. This was tested only against mock servers.
- `lemmata models info` says whether a model needs a fine-tune or `--trust-remote-code` before it classifies. It reads that in the model's config, and no longer in its tags.

### Changed: how a model loads
- A token id past the vocabulary of the model is an error. On an NVIDIA GPU, it broke every later answer of the run.
- A classifier that is not an NLI model is refused with the command that can use its encoder.
- A Hub repo without `model.safetensors` or `tokenizer.json` is refused with the command that gets or makes that file.
- The line `Loaded` names the directory of the model.
- A model that computes something that is not a number, for example because its weights are damaged, gives an error that names the item and the model. It gave an answer with the confidence 0.25.

### Changed: commands with a new name
The old names work until v0.3, with the same flags and exit codes. Each one prints one line on stderr that names the new command. The text tables are not those of 0.1.5, so a script must read the JSON.

| 0.1.5 | Now |
|---|---|
| `lemmata download -c MODEL`, `lemmata pull` | `lemmata models download MODEL` |
| `lemmata download --verify-only -c MODEL` | `lemmata models inspect MODEL` |
| `lemmata info`, `lemmata info -c MODEL`, `lemmata info --inventory` | `lemmata models` |
| `lemmata info --inspect-dir DIR`, `lemmata info --local-dir DIR` | `lemmata models inspect DIR` |
| `lemmata inspect -c MODEL` | `lemmata models inspect MODEL` |
| `lemmata test ...` | `lemmata eval ...` |
| `lemmata report ...` | `lemmata eval --iterations 3 --warmup 2 ...` |
| `lemmata experiment ...`, `lemmata ab ...` | `lemmata compare --paired ...` |
| `lemmata teacher refresh ...` | `lemmata probe refresh ...` |
| `lemmata conformal --file FILE ...` | `lemmata conformal fit`, then `lemmata conformal eval` on other items |

- **`eval` is `test` and `report` in one command.** It has the flags, the text, and the gates of `test`, and `--format`, `--output`, and the timed passes of `report`. `--format json` gives the JSON of `test --json`, and `--iterations` adds `speed`, `uncertainty`, and `performance` to it. The JSON, CSV, and compact formats of `report` stay as they were only under that name. A path of `--output` that ends in `.html` gets a web page, also from `report`, which wrote JSON to it.
- **`compare --paired`** takes every flag of `experiment`. Without `--paired`, `compare` ranks models side by side, as before.
- **`lemmata models` lists the recommended models.** In 0.1.5 it was a second name of `info`, so a script that reads its output has to change. It has no `-c`, `--inventory`, `--inspect-dir`, or `--local-dir` any more, and the error names what replaces each one.
- **`finetune run --auto-eval` scores with `eval`.** `val_report.json` beside the artifacts is now the JSON of `eval`: the metrics are at the top level, and the timed passes are in `speed`. It was the JSON of `report`, so a script that reads the file has to change.

### Changed: numbers that differ from 0.1.5
- **`test` and `report` print the same number for the same metric.** They had two scoring loops with other rules. The table at the top of `tests/eval_golden_test.rs` holds the definition of every metric.
  - ECE and Brier are `null` in JSON and `N/A` in a table when they do not apply. They were 0.0, which reads as perfect.
  - The soft accuracy of a score question divides by the span of its own rubric, and not always by 5.
  - AURC gives equal confidences their average rank, so the order of the rows no longer changes it.
  - Macro-F1 is the mean over the questions of every type. NLL covers every type.
  - The Brier score of a yes/no question is 0 to 1, as documented. It was twice that.
  - ECE leaves out score questions, whose level probabilities have no single right answer. A schema with only score questions has no ECE. **An old `--max-ece` gate on such a schema fails now, and says that ECE does not apply.** Remove the gate there. `test --baseline` compares only the accuracy of a baseline from 0.1.5 or older, and asks you to save it again.
  - A gold label that the schema does not have is left out of the metrics, and a warning names it. It counted as a wrong answer. **With a gate or a `--baseline`, such a label fails `test`.**
  - `compare` follows the same rules, so its ECE and Brier columns change too.
  - The ledger lines of 0.1.5 and older keep the old numbers. Start a new ledger before you compare NLL, macro-F1, or ECE between runs.
- **`experiment`, `defer`, `conformal`, and `calibrate` measure as `test` does.** Each had its own scoring loop, so the points above now hold for them too: Brier, AURC, macro-F1, and an ECE of `null` for scores and label sets.
  - **A verdict of `experiment` can change.** Macro-F1 now counts yes/no and score questions, so it is one of the verdict's tests for these schemas too, and the correction for several tests is stricter.
  - A gold label that the schema does not have is left out. It counted as wrong, which made a coverage or a certified accuracy look worse than it is. A label in a list of one, `["billing"]`, counts.
  - `defer fit` gives the accuracy of a threshold that keeps no item as `null`, not 0.
  - `calibrate --loss ece` fits scores and label sets on their NLL, because they have no ECE. Cost weights no longer weight its rows.
- **A stock model is asked for sets when at least half of the gold labels are sets** (more than one label, or none): by `climb`, and by `compare --paired` against a model that serves sets. Both say so. In a climb, val decides that for all its commands. From 1 in 20 on, `climb init` writes `multi_label` into the fine-tunes, and a plan that uses `micro_f1` asks its stock models for sets. Asked in the wrong form, a stock model lost to a fine-tune for no reason. A trained model keeps its own form, unless you give `--multi-label`.
- **`probe refresh` and `teacher round` measure val as `test` does**, so their gate can decide otherwise than before.
  - A question with label sets counts. It was left out.
  - Score questions no longer count in the ECE, which is `null` for a schema with nothing else.
- **`compare` judges the difference between two models more strictly.**
  - `significant_diff` and the `*` in the table follow McNemar's exact p-value, with a Holm correction over the models that are compared with the first one. The chi-square approximation called 6 answers against 0 significant, however many models there were. The JSON has the new fields `mcnemar_p` and `mcnemar_p_holm`, and keeps `mcnemar_chi2`. The table shows the corrected p-value in place of the chi-square.
  - The test counts an answer as right by the same rule as the accuracy.
  - Cohen's kappa is the mean of one kappa per question. It pooled the answers to all questions, whose labels have nothing to do with each other.
  - The latency leaves out the time to load the weights, which `cold_load_ms` in the JSON gives. On a few items, the latency was mostly that time.
  - `--slice-by` leaves out a slice without a labelled item, and shows `N/A` in place of an accuracy of 0 % when nothing is labelled.
- **`ood fit` and `ood score` read the embeddings of the frozen encoder.** They measured the distance on hashed words, and `--fpr 0.05` flagged 11 to 12 % of new support tickets that belong. One threshold for both signals now keeps the rate. A profile from an older version is refused, with the command that fits a new one.
- **`taxonomy run` escalates on the geometric mean of the probabilities on the path**, the new field `path_score`. Their product, which it compared before, falls with the depth, so that a deep path escalated for its length alone. `--raw-path-product` goes back to it.
- **`taxonomy bench` warms up** before it measures, as `bench` does. The first pass, which loads the model, was part of the times.
- **An ensemble answers yes at a probability of exactly 0.5**, as every other command does, and a tie goes to the first option of the schema. Its latency is the sum of its members' times in every path, because they run one after the other.

### Changed: how data files are read
`dataset import`, `dataset split`, and the commands that run a model read the same file with different rules, so a row and its copy could get other texts and ids. One reader now serves all of them.

- **A column with the bare name of a question is a label in every command**, and a notice says so. It was an input for all but `dataset import` and `dataset split`, so the model could read the answer. With `--label-map` it stays an input.
- **Every command cleans a text as `dataset import` does**: a line ends with `\n`, and byte order marks and NUL characters are left out. So a model reads the same text at every step. A text that has such characters can get another answer than in 0.1.5, and the `char_span` of its `evidence` counts in the cleaned text.
- **A label that nobody can read no longer drops its row.** Null, empty, and unreadable labels (such as `0.2` for yes/no) are left out of the metrics, so `sample_count` can go down, and a warning counts them. `finetune prepare` leaves them out of the bundle too, and says how many. `test` and `experiment` judged other rows of the same file before. `dataset import --strict` stops.
- **A split made again with the same seed gives other files**, because `dataset split` now balances every class of every question. Split files on disk stay valid, and the leakage checks still match their rows, whose keys 0.1.5 had sorted, with raw copies.
- **A split written with `--preprocessor` or `--trajectory-format`** is read as it is, as a file or as a directory. Other flags than it was made with, or an edited split file, are refused.
- `id` and `item_id`, in any case, never reach the model. A repeated id gets `#1`, `#2`, and so on in every command.
- **`schema infer` gives a 1 to 5 rating five levels**, not six, and says how to move the labels to 0 to 4. The fields of the input beside `ground_truth` are no longer taken for questions.

### Changed: the teacher
- **`--max-teacher-usd` is a hard ceiling for `--teacher`.** teacher.py sets aside the most that a request can cost before it starts. Items in flight could overshoot the budget before. Up to one request's highest cost stays unspent, and replies of `openai:` and `gemini:` models are limited to 8192 tokens under a budget. A request whose reply is lost counts at its highest cost, also in later runs, because the provider can bill it.
- **Ctrl-C keeps the answers in flight.** teacher.py finishes the items that it has begun and starts no other one. A second Ctrl-C kills it.
- **An item that times out on every try gets an `error` line** when the provider answers other requests, so `teacher round` finishes its round. `--retry-errors` asks for it again.
- **An answer journal names the prompt, and not the whole of teacher.py**, so a new version of lemmata goes on with an old journal while the prompt is the same. Journals from 0.1.5 stay valid. A val audit that was only in the cache is paid for once more.

### Changed: where models and temperatures are
- **New downloads go to `~/.cache/lemmata/models`** (`$XDG_CACHE_HOME/lemmata/models`), so that every working directory finds them. A checkpoint that is already in `./models/` is still used, and is updated there.
- **`lemmata download` gets only the checkpoint that you name.** `english` is 0.8 GB, not 2.2 GB. Its repository also has copies of `multilingual` and `typed-decisions`, so download these by name.
- **An update of a model keeps the files that you changed.** A changed file moves to `<name>.before-update`, and a line names it. Your `lemmata_calibration.json` stays when the weights did not change.
- **`calibrate --persist-to-model` on a read-only model** writes to `~/.config/lemmata/calibrations`. lemmata applies that file only to the same weights.
- **An adapter calibrated by 0.1.5 now uses that calibration.** `calibrate --persist-to-model` had written it into a directory named `lemmata_calibration.json`, which nothing read. The next `calibrate` renames the old directory to `lemmata_calibration.json.v0.1.5`.
- **Fingerprints cover `training_manifest.json`**, and the ids of fine-tunes look like `...@v2:2fe0baf9e`. Probes, profiles, ensembles, and policies that 0.1.5 wrote still match their model.
- `gpu doctor` says whether it found a Hugging Face token. It does not ask the Hub about it.

### Changed: fine-tuning
- **A fine-tune starts sooner.** Every new `--out` made its own Python environment, and Python compiled PyTorch again in each. Runs with the same `train.py` now share one, and `lemmata gpu setup` prepares it.
- **A fine-tune of a Laya model loads its base in seconds.** It drew random numbers for all weights first, and then replaced them, which took a minute or more on a busy host. The same seed now starts with other LoRA weights, so its results differ a little from those of 0.1.5.
- **The CUDA wheels and gradient checkpointing are no longer part of the run id**, so a run can go on with `--resume` on another GPU host. Every run id is therefore new, and **a checkpoint of 0.1.5 or older cannot be resumed**: finish such a run with the old version.
- **The schema and the val and cal splits are part of the run id now.** Two runs that differed only there had one id, and so one remote folder and one name in the ledger.
- `--resume` also refuses other base weights with the same shapes, and other values of the flags that change the model when `train.py` is started by hand.
- **The run ledger has the val metrics of every fine-tune**, also without `--auto-eval`. `eval_source` says who measured them: `train_py_val` or `candle_val`.
- `--lr` also moves the learning rate of the heads, which keeps its ratio to the encoder's. Give `--lr-head 1e-4` for the old rate.
- A fine-tune in which no validation was better than the base model's exports a model equal to the base, with `best_step: 0`, and says so at its end.
- **New heads (`--direct-head`, or a base encoder without a task head) learn on small data sets.** They start with a learning rate of 1e-3 instead of 1e-4. The val loss that picks the best weights is now the loss after calibration, because new heads get too confident while they still learn. Early stopping waits for a third of the steps. The other heads train as before.
- **`climb run --budget-usd` is one budget for all climbs with the same ledger.** Every edit of the schema, the splits, or `--max-len` opened a new one before.
- **`climb`** refuses `ensemble_top_k` and `defer_targets` without a `cal.jsonl`; it fitted them on val before. A cascade's `metrics.accuracy` is System 1's own, and the accuracy with System 2 is in `cascade.effective_accuracy` and in the board column `With S2`. `climb board --slice-by --format json` prints one object, `{"runs", "champion_slices"}`. An interrupted fine-tune adds a `climb_interrupted` record to the ledger.

### Fixed
- **A score label outside the levels of its question trained as the nearest level.** It is left out, and a warning counts such labels.
- **A choice key that holds a colon, such as `api:billing`, was read as `api`.** With a description, `--class-weights` and `teacher_probs` refused such a key. In a schema with several questions, a label column that does not name its question lost these labels. `explain` could compare other options than those you named. The whole key counts now. The part before the colon still names an option, but only when no other option shares it.
- **A direct classifier read the column of another option**, when two keys such as `api:billing` and `api:limits` have the same start and a description was edited after the training. It finds the column by the whole key now.
- **A taxonomy used the branch of another option**, when two options such as `api:billing` and `api:limits` have the same start and only one has a branch. `taxonomy show` counted too few leaves. A branch belongs to the option with its whole key now.
- **After a fine-tune, the ECE limited the temperature of scores and label sets**, which have no ECE. `train.py` now fits them on their loss alone and leaves them out of the mean ECE, as `calibrate` does.
- **`train.py` counted another answer for a score than `eval`**: the most probable level, and not the one nearest to the mean. So the accuracy and the macro-F1 on the val split differed. Early stopping reads the loss, so no training changes.
- **A fine-tune of a Laya model on the CPU measured another model than the one it saved.** In evaluation without mixed precision, PyTorch left out the LoRA of the decision head. So the val metrics, the best step, early stopping, and the temperatures were wrong. Train such an adapter again.
- **lemmata ran on the CPU without a message when the GPU did not open**, for example a full one. The CUDA build says it now, with the reason.
- **On a full GPU, the error said to download the model.** It now says that the GPU has no memory left, and what to do.
- **Two `train.py` in one directory mixed their checkpoints.** The second one now stops with a message, and `finetune run` and `finetune prepare` stop before they change the bundle or the events of the first one.
- **Some mistakes in the input had no message.** `--stdin` names a line that starts with `{` and is not JSON, because all of that line is then the text. `teacher label --audit-val` counts the gold labels that the schema does not have. `climb board` says when its runs were scored on different val files.
- **`taxonomy run --format csv` wrote a broken row** for an id or an option with a quote in it.
- **The files of an adapter named the folder of the base model on the training machine.** They name its Hub repository now.
- **`finetune verify`, `finetune prepare`, `eval`, `compare --paired`, and `dataset verify` crashed on a SHA-256 in a manifest that was not ASCII text.** They now say that it is not the right one.
- **A training on the CPU stopped when another program had filled the GPU.** PyTorch opened the GPU for it too. It does not now.
- **The minimum Rust version is 1.94.** `Cargo.toml` said 1.89, but `candle-core` 0.11.1 does not compile on x86-64 before 1.94.
- **Every gate passed on an empty file.** `test` and `report` printed a warning and ended without an error when the data source had no items. They fail now.
- **`test --baseline X --save-baseline X` saved a run that had failed its gates**, and the next run was compared with that one. A baseline is now saved only when every gate passes.
- **An output could replace a file that the command reads**, when both paths were the same: with `test`, `report`, `experiment`, `classify`, `ensemble`, `calibrate`, `defer fit`, `ood`, `probe fit`, `schema infer`, `taxonomy run`, `teacher select`, `teacher label`, `dataset import`, and `dataset split`. They refuse that path now, also when `--data-dir` or `--dir` finds the file. They also refuse two outputs with one path, because the second one replaced the first.
- **`experiment` could decide a verdict on a question with a few labels.** For macro-F1, the floor of `--min-eval-units` counted the items of all questions together, so a question with 4 labelled items could give `REGRESSED`, and one with 8 `PROMOTE`. The floor now holds for the question with the fewest.
- **`experiment` with several `--candidate` did not correct for their number**, so each more equal model was one more chance of a false `PROMOTE`. A promotion now needs p-values that are corrected over all the candidates, and the report says how many there were (`candidates_compared`). A regression is still judged for each candidate alone.
- **`experiment --alpha 5` called every difference significant.** `--alpha`, `--confidence`, and `--target-accuracy` must be between 0 and 1 now.
- **A command that writes one report, profile, or schema wrote over the old file in place**, so an interrupted run left a damaged file. The new file now replaces the old one when it is complete. The output can still be a link or a device, such as `/dev/stdout`. For `experiment`, a path that cannot be written no longer loses the comparison.
- **The report of `experiment` said "95% CI" with any `--confidence`.** Its list of flips also left out a score that went from right to wrong within one level, and counted two kinds of flips as one when their labels were the same.
- **The Markdown report of `experiment` did not have the warnings of the leakage check**, such as `LEAKAGE OVERRIDDEN`. Only the table on the terminal had them.
- **`ensemble --fit-weights` did not say which gold labels it could not read.** A warning counts them now, as in every other command.
- **`lemmata ensemble` and `--ensemble` could give two answers to one question.** One picked the answer before the probabilities were rounded, and the other after it, so a near tie went to another option. Both report the same answer now.
- **`test --slice-by` left out a slice without a judged answer** and did not say so. The table and the JSON (`slices_left_out`, `slice_items_left_out`) now count these slices and their items.
- **`ood fit` wrote over the old profile in place**, so an interrupted run left a damaged file. The new profile now replaces the old one when it is complete.
- **`taxonomy run` and `taxonomy bench` showed the model a label column** such as `target_coarse`, because they read the file without the questions of the taxonomy.
- **`finetune verify --schema` ended with exit code 0 when the model was trained on another schema**, although its table showed FAIL. It ends with 1 now.
- **A truncated `trained_inputs.sha256.bin` passed the leakage check.** A file cut to 0, 8, or 16 bytes read as a filter that knows no trained row, so `finetune verify` printed PASS on test rows that the model had trained on. It is an error now.
- **A journal with one answer per item was reused for `--teacher-samples 5`**, when 0.1.5 had written it.
- **Two runs with the same `--output` both paid** for the same items. The second one now stops.
- **`--max-teacher-usd` had no effect on a `--teacher-cmd` that reports no `cost_usd`.** The run now stops at its first answer, and says so.
- **A JSON `null` counted as an option named `none`**, and a correction that was cut off gave the answer before it. teacher.py asks again for both.
- A missing API key or region is one line, and not a Python traceback.
- **A GPU host trained on the newest commit of a built-in checkpoint**, not on the one that was downloaded and checked. For `multilingual` and `typed-decisions` it also looked for a folder that their repos do not have. `finetune prepare` pins the commit, and warns when nothing recorded it.
- **`english+<adapter>` used another base without a message** when the adapter was not trained on `english`. `compare`, `ensemble`, and `experiment` refuse it, as `classify` does.
- **`--adapter` refused a PEFT adapter whose `fan_in_fan_out` is `null`**, which is what Axolotl writes. It counts as false now, as in PEFT.
- **lemmata could change files in the Hugging Face cache** through a link in a model directory, with `finetune merge` or `calibrate --persist-to-model`. Other projects read that cache. lemmata now replaces a file and never writes through a link, and it refuses a target directory in that cache.
- **A model outside `models/` took its temperatures from `./models/laya`.** They come from the model's own directory.
- **A probe was used when nothing could tell whether it was fitted on that model.** That is an error now.
- **`eval`, `classify`, `defer`, and `bench` split a long text another way than `probe fit --chunk-strategy` did**, so a probe read other embeddings than those of its fit. They now follow the probe bundle, unless you pass `--chunk-strategy`.
- **`dataset import --score-offset -1`** ended with "unexpected argument '-1' found". It worked only as `--score-offset=-1`.
- **`finetune prepare --forbid-test` could pass a training row in the test data**, because a CSV file and its import gave the same row other texts.
- **The class names of a Parquet file were used for other columns, and in a directory for other files**, which gave wrong labels without a warning.
- **`--clean-email` left the notice "intended only for the person or entity to which it is addressed" in the text**, and a signature whose first line reads like a sentence.
- **Two long ids could become one.** Only the first 16 digits or so are left of a whole number that has 20 digits or more in JSON, so two parcel numbers read as the same id. A warning now counts such rows. Write these numbers as text, in quotes.
- **A JSON file such as `{"rows": [...]}` became one item, with the labels in its text**, when one element of the list was no object, such as a `null` at its end. Its rows are read as those of a plain list now.
- **A CSV file with `;` between its columns was read as one column**, with the labels in the text. Excel writes such files in many countries. Its columns are read now, and a warning says so.
- **One item that the model could not read took the answers of all others away.** `classify` now writes the others, and then fails and says how many items have no answer.
- **A command whose reader goes away**, as in `lemmata defer fit … | head -1`, ends quietly with exit code 141. It ended with a panic, or with exit code 0.
- **`dataset split --no-cal` left the `cal.jsonl` of an earlier split in the folder**, whose rows can be in the new `train.jsonl` too. A split now refuses a folder that has a split file which it does not write, and names the file.
- **A binary column of a Parquet file became the text `b'caf\xc3\xa9'`.** It is read as UTF-8 now.
- **`--dir` left out a folder without a message**, if its name was `target` or if it could not be read. The first is a warning now, and the second an error.
- **`dataset import --text-col` and `--state-cols` left out the other columns without a message.** A warning names them now. And `--state-cols subject,body` gave the model `body` first: the order is that of the flag now.
- **`dataset import --normalize-nfc` knew 32 accented letters.** It now writes real Unicode NFC.
- **`teacher round` never queued a row again that the budget had left without an answer.** The next round takes it.
- **After an update of a model, `--cache` gave the answers of the old weights**, and probes, OOD profiles, and ensembles that were fitted on them still loaded. Only the header of the weights counted, and a retrained model has the header of the old one. The fingerprint now covers the SHA-256 that the download recorded. `defer run` warns when its policy was fitted on other weights, also for a built-in checkpoint. Files that were fitted before stay valid. `--embedding-cache` of `probe fit` had the same fault.
- **An adapter loaded on retrained weights of its base without a message**, for the same reason. An adapter that this version trains names the SHA-256 of its base. On other weights it is an error now, and with `--allow-base-mismatch` a warning.
- **`download --target-dir models/laya` was ignored**, because the default had the same text. So was `--local-dir models/laya` of `info`.
- **`gpu setup --nvme-dir` wrote a relative folder to `.env.lemmata` as it was typed**, so a shell in another folder put its caches there. It writes the whole path now.
- **A Hugging Face repo in the layout of Laya, without a `config.json` at its root**, was downloaded in full, and then no `-c` could use it.
- **A `model.safetensors` alone in `./models` hid a complete copy in the user's cache.** Weights count only beside a config or the record of their download.
- **An error message could send control characters of a downloaded file to the terminal.** They are left out.
- **`climb run` ranked a model that had trained on rows of val.** It refuses one now, as `eval` does. `--allow-leakage` scores it, and its record says so.
- **`climb finalize` scored the same test rows twice** after one empty line was added to the file. It compares the rows now, not only the bytes.
- **`climb finalize` did not know the `--max-len` of `climb run`**, so without the flag it scored another model than the champion. The ledger holds the length now, and `finalize` uses it.
- **New weights at the path of a climb candidate kept the score of the old ones** with `--resume`. They are scored as a new trial.
- **Two `climb run` in one directory** scored and trained every candidate twice. The second one now stops.
- **`calibrate`, `defer fit`, and `ensemble --fit-weights` took the items that a fine-tuned model was trained on.** The model is surer of them than of new ones, so the temperatures were too low, a policy kept answers that the model gets wrong, and its weight in an ensemble was too high. The commands stop now, and `--allow-leakage` goes on. The whole `val` or `cal` split still passes.
- **`ood fit --fpr 0.05` flagged 11 to 48 % of new items** when its file held several wordings of each case, or rows that a fine-tuned model was trained on. Items with the same `leakage_group_id` count once now, in `conformal fit` and `compare --paired` too, `ood fit` refuses training rows as `conformal fit` does, and `defer fit` warns that its bound counts every item.
- **`experiment` checked only the candidate for training on the test split.** A fine-tuned `--base` that had trained on it looked better than it is. Both are checked now.
- **`dataset doctor --find-label-errors`, `probe fit`, `probe refresh`, and `teacher round` fitted one probe after the other.** From about four labels, each small matrix product was also split over all threads, and waited for the slowest one. The fits run in parallel now, and the probes are the same, bit for bit.

### Fixed: wrong results without an error
- **A full fine-tune into a used directory served the older adapter.** `train.py` now removes the model files of an earlier run before it exports, and refuses a directory with a model that no fine-tune wrote. lemmata refuses a directory whose weights are not the ones its `training_manifest.json` describes.
- **Input columns such as `target_audience` vanished from the text the model reads.** `label_<x>` and `target_<x>` are labels only when the schema has a question `x`. A `gt_<x>` column is always a label. A row with both `ground_truth` and `label` no longer shows the second one to the model.
- **`experiment` could say PROMOTE on two items with no accuracy gain.** A promotion now needs at least 20 labelled units, a test over whole items or leakage groups, and a Holm correction over the metrics tested. A lower NLL alone gives INCONCLUSIVE. A worse score error or multi-label F1 now counts as a regression, and a worse ECE only when its interval is clear of zero. Each metric needs the 20 units for itself. A model with better answers but a worse ECE gets PROMOTE_WITH_CALIBRATION.
- **`--resume` took a checkpoint from another run**, and forgot the best result and the early-stopping state. A resumed run now equals one that never stopped.
- **A fine-tune could export a model with a higher validation loss than its base.** Early stopping now starts from the validation loss of the base. The untrained heads of a direct classifier are never exported.
- **`dataset split` gave `train` too much of a class** when the schema has more than one question: in a balanced set, a class could have 1 item in val and 1 in cal instead of 10.
- **An adapter loaded on another base with the same shapes** and answered garbage. A damaged `training_manifest.json` turned the integrity checks off, and is now an error.
- **Parquet rows with NaN or infinity disappeared.** They are read, with `null` in place of the number. Every row that cannot be used is counted and named by its line.
- **`defer fit` read a yes/no label written as `1.0` or `yes` as wrong**, and left out choice labels written as numbers. Every command now shares one label parser, and `finetune prepare` writes its result for `train.py`, which read some labels in another way. An empty or unreadable label counts as no label, not as `false` or 0.
- **`ensemble --weights` skipped entries it could not read** and took `nan` and negative numbers. Float flags refuse `nan` and `inf` everywhere, and a cost weight must be positive in a file too.
- **`finetune merge`** works for direct classifiers, copies their heads and calibration, and keeps the whole training manifest.
- **`finetune verify --allow-leakage`** skipped the integrity checks too. It now excuses only the overlap with the test data. On `experiment`, `test`, and `report` it no longer excuses input that was preprocessed in another way than the training data.
- **A `finetune prepare --dry-validate` in a directory with a model of your own** marked that model as the output of a fine-tune, and the next training deleted it.
- **`--label-map dept=annotations.dept` left the label in the text** that the model reads.
- **A `--group-col` that no row has** was ignored, and rows of one group landed in more than one split. It is an error.
- **`dataset import` and `dataset split` sorted the keys of a JSON row**, so the text differed from what other commands read. The order in the file is kept.
- **`finetune prepare` copied a JSONL split as it was**, and `train.py` dropped rows in another layout. It now always writes the canonical layout, and stops at a malformed line.
- **A preprocessor ran twice** on files that `dataset split` had written with it.
- **`--clean-email` deleted real text**: any paragraph with the word "confidential", short messages that look like a signature, and a mail that is one paragraph about legal terms.
- **Options longer than a tournament round all scored infinity**, and a question that filled the window made the model score an empty text. The options are cut evenly, and the second case is an error.
- **`train.py` silently cut or dropped Laya questions with many options**, and ignored `hypothesis_template` for masked-LM models.
- **`train.py` logged wrong validation numbers**: macro-F1 mixed questions, multi-label metrics were 0, and `train_loss` was not reset after each validation. `val_true_nll` is new.
- **A teacher's answer with nested JSON, or with a `<think>` block, was thrown away.** A label could also be read from inside an unclosed `<think>` block.
- **A probe's temperature was fitted on as few as one answer** by `probe refresh`. It needs 30.

### Fixed: wasted money
- **`train.py` crashed with exit 139 on a host whose newest Python is 3.15.** PyTorch 2.13 fails there while it loads weights. `uv` now picks Python 3.11 to 3.14.
- **`climb` found an impossible fine-tune only after it had trained.** Every fine-tune is checked before the first one starts, and `--method full` can be scored.
- **`--budget-usd` did not count the GPU time of interrupted attempts.**
- **A crash after the training made `--resume` train, and bill, the finished run again.**
- **A budget or a price that is negative or not a number** switched the check off. It is refused.
- **One item that a teacher refuses for good stopped `teacher label`** at every rerun. It is recorded and skipped, and short provider outages are retried.
- **`teacher round --tier 2` after `--tier 1` skipped every round.** It now trains on the rows that are already labelled.
- **Two runs that shared the decision cache lost each other's answers**, and a cache file that could not be read or written stopped the run before it printed anything.
- **`finetune run --auto-eval` lost the record of a paid run** when its report failed or could not start.

### Fixed: smaller problems
- **The decision cache served a model's old answers after it was retrained in place.** A model folder passed as `-c` is now fingerprinted with its heads and `training_manifest.json`, not only its weights' header.
- **A probe on an adapter hashed the adapter file for every item.** It is hashed once.
- **A teacher could state more confidence than its own probabilities gave.** The gate now takes the smaller of the two, for `--min-teacher-confidence` and for the confidence that weighs the row in training.
- **`train.py` ran precompiled kernels from the Hub.** transformers 5 fetches them on its own; `train.py` now sets `USE_HUB_KERNELS=NO` unless you set it, and refuses an `hf:` base whose `config.json` asks for a Hub kernel, `flash_attention_*`, or a quantization method.
- **ModernBERT NLI models with `classifier_pooling: cls` failed on CUDA.**
- **`calibrate --persist-to-model` made every probe fitted on the model unusable**, and kept the ids of the policies fitted on the old calibration.
- **Distillation gave a NaN loss** at `--distill-temp` below about 0.01.
- **`climb run` failed late on a bad stage.** An `ensemble_top_k` outside 2 to 5, or a `defer_targets` value not strictly between 0 and 1, is now refused when the plan loads, before any stage runs.
- **`climb finalize` could compare the champion with itself.** It takes the best zero-shot run, or the one that `--baseline` names.
- **A smoke-test fine-tune could become the climb champion** or join a top-k ensemble. `finetune run --smoke-test` now marks its ledger record, as `climb run --smoke-test` did.
- **`finetune run` printed "train.py failed (exit None)"** when train.py was killed. It now names the signal, as in `signal: 9 (SIGKILL)`.
- **`lemmata download` accepted a folder that held only another checkpoint**, and `lemmata info --inventory` left out `hf:` downloads. The login works with the older `huggingface-cli` too.
- **The CUDA release build's glibc check passed** when `readelf` found no GLIBC_ versions at all.

### Removed
Each of these commands and flags ends with exit code 2, and the error names what replaces it.

- **`lemmata learn`.** `lemmata guide` keeps the workflow recipes, and `guide --samples DIR` the sample files.
- **`classify --taxonomy`**, with `--path-threshold` and `--beam`. `lemmata taxonomy run --schema FILE` gives the same answers. It has no `--stdin`, `--limit`, `--extensions`, or `--no-recursive`.
- **`classify --url`.** It read a page with a home-made HTML parser, and could be pointed at local files. Extract the text yourself and pass it as one text: `lemmata classify "$(curl -s URL | your-html-to-text)" --labels billing,technical`. (`--stdin` reads one item per line.)
- **`--shortlist-k`.** It dropped options by matching words against a fixed list of support-ticket synonyms, and could drop the right one. Schemas with many options run in rounds without it.
- **`calibrate --adaptive` and `--adaptive-gamma`** (Q-ATS). The scaling read hashed words. Temperatures for each question type and `--fit-label-bias` stay.

From the Rust library: the guardrail policy engine, the web page reader, the option shortlist, hashed word features, the MLM prompt renderer, `email_questions`, `compute_arena_slice_matrix` (`ExperimentRunner::run_arena` gives the same table), and the second `TrainedInputsFilter`.

### Security
- **`finetune run` with a built-in base could run Python code from the folder of the model**, when its `tokenizer_config.json` or `encoder/config.json` named some. So a `models/` folder in the project of another person could run code as you. No code of a base runs now. For NeoBERT, which needs two modules of its repository, `train.py` names their commit and their SHA-256. Versions 0.1.1 to 0.1.5 have this fault.
- **An API key could reach the screen and the files of `teacher label`**, when a provider repeats it in an error, such as `Invalid token: Bearer <key>`. The answer journal and `<name>.rejected.jsonl` are files that people share. teacher.py now writes `***` for it. Look for your key in the files of earlier versions, and replace it if you find it.
- **A Parquet file could run code from the folder that you were in.** lemmata reads Parquet with `python3` or `uv`, and started them there. Python then imported a planted `json.py` or `pyarrow.py`, and `uv` ran the Python of a planted `.venv` or installed pyarrow from the index that a planted `uv.toml` names. In 0.1.5 this was `dataset import`. Both now start in `/`.
- **A warning could send an escape sequence from a data file to the terminal**, such as one in an id or a label. Warnings and tables show plain text now.
- **The project of another person could choose what `uv` installs and runs for `finetune run`, the command of a bundle, and the teacher**: with a `.venv`, a `uv.toml`, a `pyproject.toml`, a `.python-version`, or a `train.py.lock`. `uv` looked for them in the folder that you were in and in the folders above it, and `uv run` started the Python of that `.venv`. It starts in lemmata's own folder now, beside empty ones. Your own `~/.config/uv/uv.toml` counts, so put the package index of your company there, or set `UV_DEFAULT_INDEX`.
- **`train.py` ran a `json.py` that already was in the folder of its bundle**, such as `runs/ft_latest/bundle` in somebody's data. It imports nothing from there now. The Python processes that it starts import nothing from the folder that you are in, where a planted `multiprocessing.py` ran.

## [0.1.5] - 2026-12-17

### Added
- **`lemmata ood fit` and `ood score`.** An out-of-distribution profile from two signals: the energy of one question's logits, and each item's word-feature distance to its class centroid. Each threshold flags `--fpr` (default 0.05) of in-distribution items, and a profile scored with another model is refused.
- **Probes for every question type.** `probe fit` fits every question a probe can learn into one bundle (`--question` picks some): noul questions get a binary logistic probe, and score questions an ordinal softmax probe trained with the fine-tuning loss. `--probe` takes a bundle in `classify`, `test`, `report`, and `defer fit`/`defer run`. Teacher rows weigh `--teacher-weight` times their confidence, and `--embedding-cache` embeds only new items on a refit.
- **`lemmata probe refresh`** (also `teacher refresh`). It refits the bundle on train plus `--teacher-data`, fits temperatures and, with `--target-accuracy`, a deferral policy on cal. It promotes the new bundle only if val accuracy and val NLL do not get worse (`--max-val-acc-drop`, `--max-val-nll-rise`).
- **Distillation in fine-tuning.** On a teacher row with `teacher_probs`, the loss is `alpha` × the task loss + (1 − `alpha`) × `T²·KL(teacher ‖ student)` (`--distill-alpha` 0.5, `--distill-temp` 2.0). Each row weighs `--teacher-weight` (0.7) times its confidence; gold rows weigh 1. Multi-label uses binary cross-entropy against the teacher's probabilities. The manifest records the settings and the gold and teacher row counts.
- **`lemmata teacher select`.** It queues the unlabeled items System 1 is least sure of: deferral risk, conformal set size, ensemble disagreement (`--ensemble`, a model list or an ensemble file), or an `--ood` profile, refused when fitted with another model. It drops near-duplicates (MinHash) and items already in train, val, cal, or test.
- **`lemmata teacher label`.** One JSONL protocol to any teacher:
  - `--teacher-cmd "<cmd>"`;
  - or `--teacher bedrock:`, `anthropic:`, `openai:`, `gemini:`, `vllm:`, or `openai-compat:` through an embedded PEP 723 `teacher.py` that `uv` runs. Logprobs from an OpenAI-compatible server become `teacher_probs`, and `--teacher-samples N` votes.

  The Rust binary gains no dependencies.
- **The bad-teacher gate.**
  - Every answer is checked before it is written: a queued id answered once, one label among the options per question (a list is refused), valid probabilities, `--min-teacher-confidence`.
  - `--audit-val` scores the teacher on gold val rows sent without their labels, and stops below `--min-teacher-val-acc`.
  - `--max-teacher-usd` caps the spend, and fails closed: teacher.py prices a model only by its exact id (a Bedrock or Vertex prefix and a version or date suffix aside), and under a budget refuses to start for a model without a list price unless `--price-in-per-mtok` and `--price-out-per-mtok` are given. Claude Haiku 5.5 is billed at its higher rate above 100K prompt tokens.
  - Answers are saved as they arrive, so a rerun pays only for the rest.
- **`lemmata teacher round`.** The flywheel. Each round selects, labels, and merges the teacher rows with gold train. Then a Tier 1 probe refresh, a Tier 2 distilled fine-tune, or both, is promoted only if gold val does not regress. The round refits the deferral policy and records a `teacher_round` in the ledger. A table shows each round's rows, val accuracy, certified coverage, deferral rate, and $/1k correct. Interrupted Tier 2 training exits 75 and resumes.
  - With `--adapter`, Tier 2 retrains the way the adapter was trained, as its `training_manifest.json` records: its base when `-c` is left at `english`, its chunk strategy and windows, max length, and head settings. `--chunk-strategy`, `--max-windows`, and the global `--max-len` override them.

### Changed
- A JSONL row's `metadata` object is never part of the text a model reads. Before, a row without a `state` field passed its metadata to the model. Such rows now read differently, and their decision-cache entries and training-row hashes change.

### Security
- `teacher label` sends item text to the teacher you choose, and nothing else leaves the machine. Credentials come only from the environment or the provider's credential chain; a custom server URL gets `TEACHER_API_KEY`, and a URL holding credentials is refused. See SECURITY.md.
- Val, cal, and test stay gold: `select`, `label`, `probe refresh`, and `finetune prepare` refuse a teacher row in any of them. Teacher rows a model trains on are hashed into its `trained_inputs.sha256.bin`, so the leakage checks cover them.
- The teacher commands need the `--trajectory-format`/`--preprocessor` flags their split was written with (and a preprocessor needs a split written with it). They read split and pipeline files as written and rewrite only the raw pool, so a raw copy of a split row in the pool is never queued, and no file is preprocessed twice.
- A teacher row that repeats a val, cal, or test item is dropped by `probe refresh` and refused by `finetune prepare`.
- train.py loads `trainer_state.pt` with `weights_only=True`, so a planted checkpoint cannot run code when training resumes.
- A saved teacher answer is reused only for the exact text it answered, and an audit saved for another sample is refused.

## [0.1.4] - 2026-12-17

### Added
- **Ensemble files.** `lemmata ensemble -c a,b --export-ensemble ens.json` writes the members, their ids, the weights in effect (fitted with `--fit-weights`, else `-w`, else equal), and the fit. `--ensemble ens.json` scores with the pooled ensemble in `classify`, `test`, `report`, `defer fit`, and `defer run`, and `experiment --candidate ens.json` compares it, checking every member's provenance and leakage. Loading refuses a member whose weights or adapter changed since the file was written, and scoring on the file the weights were fit on is refused as leakage (`--allow-leakage` to override). The pool's latency, and its System 1 cost, is its members' together.
- **Run ledger.** `finetune run`, `probe fit`, `ensemble --fit-weights`, `defer fit`, and every `climb` step append one JSON line to `runs/ledger.jsonl`: the model, its settings, the split it was scored on and that file's SHA-256, val metrics, latency, the cascade's cost, and for a fine-tune the GPU, wall time, and training cost. Appends take a file lock. `--ledger`, `--no-ledger`, and `--gpu-hourly-usd` (env `LEMMATA_GPU_HOURLY_USD`, default $0.805, an on-demand g6.xlarge), which `climb init` writes into a plan and `climb run` takes in place of the plan's.
- **Cost model.** System 1 and System 2 cost per 1,000 items, cost per 1,000 correct labels, and training cost, with the formulas in the README.
- **`lemmata climb`.**
  - `init` writes a starter plan sized from the training texts and the GPU.
  - `run` works through its stages: baselines, fine-tunes, recipes on the best two, an ensemble of the best three, and deferral policies on the champion. `--budget-usd` and `--max-hours` stop it cleanly before a step that would pass them. A step that fails is reported and the climb goes on, then the run fails listing it; a failed fine-tune's GPU time still counts against the budget (a `climb_failed` record). `--resume` skips what the ledger already has and runs failed steps again, and also reruns a result that another item transform or `--max-len` would change.
  - `board` ranks runs, and `--pareto` keeps those no other run beats on accuracy, $/1k correct, and p95 latency, as a table, Markdown, or JSON. The table and Markdown end with the ledger's training spend.
  - `diff` compares two runs on val, paired (McNemar, bootstrap CIs, fixed and regressed items).
  - `finalize` scores the champion (or `--run`, a climb or fine-tune run) on test, once per test split.

### Changed
- A fine-tune's run id covers every setting of its training bundle: method, hyperparameters, chunking, `max_len`, head budget, and the item transform. Two bundles that differ never share an id; a v0.1.3 run gets a new id for the same settings.
- `finetune run --auto-eval` also writes `val_report.json` beside the artifacts, and `lemmata report` JSON gains each question's NLL.

### Security
- A climb plan is treated as untrusted input. Its models, and rates that can trip a budget, are checked before anything runs.
  - A candidate may set training settings only, from an allowlist: no hooks, uploads, file paths, or wheel choice.
  - Each value is passed as one `--key=value` argument.
  - The ledger must stay inside the working directory, and a candidate id can't name a path.
- `climb` refuses a train, val, or cal file that is, links to, or shares rows with the test split. `finalize` is the only climb command that reads test; it records one `climb_final` per test file (another needs `--force`), and refuses splits that share rows with that test file. The board lists finals oldest first, never ranked.

## [0.1.3] - 2026-12-16

### Added
- Any encoder on the Hugging Face Hub: `lemmata download -c hf:<org>/<repo>` fetches a ModernBERT, DeBERTa-v2/v3, EuroBERT, NeoBERT, or Laya-compatible model into `models/hf/<org>--<repo>`. `-c hf:<org>/<repo>` then works in `classify`, `test`, `report`, `bench`, `compare`, `experiment`, `ensemble`, `info`, and `finetune`.
- Direct classifier heads: fine-tuning a base encoder without a task head trains one linear head per question on its pooled output, and lemmata serves it natively. `--direct-head` asks for this on any non-Laya model. lemmata refuses to classify with a bare base encoder and prints the command that fine-tunes it.
- `--max-len` sets the tokens per window, up to 8192 and the model's own limit, for inference and for fine-tuning.
- Fine-tuning reads long texts the way inference does: `--chunk-strategy head-tail` or `sliding-window` (with `--max-windows`, pooling the windows' logits). It also adds `--class-weights auto|none|<json>`, `--focal-gamma`, `--grad-checkpointing auto|on|off`, and `--head-max-len` for Laya. MLM verbalizer training runs in batches.
- `--trajectory-format turns|compact|errors-focused` renders agent traces as numbered turns, and `--preprocessor "<cmd>"` pipes items through a command. Both are recorded in dataset and bundle manifests and in the decision-cache key, so the leakage checks compare the text the model sees.
- Answers read in several windows carry `evidence`: the heaviest windows, the trajectory turns they cover, their share of the pooling weight, their margin for the answer, and an excerpt.

### Changed
- A fine-tuned model is served with its trained length and chunking (`--chunk-strategy auto`, the new default), and multi-label when it was trained so.
- `ensemble -c` takes what `compare` takes: checkpoints, `hf:` models, local directories, and `base+adapter`.
- `finetune verify` and `experiment` check a direct classifier's head against the digest `train.py` records. The decision-cache key covers `--max-len`, head files, and the training manifest.

### Fixed
- `dataset import` and `dataset split` keep a label named `none`, `null`, `nan`, or `n/a` when the question has an option by that name. They dropped it as a missing label, so that class was never trained or tested.
- `train.py` restores the trainable weights of the best validation step. It kept the last step's LoRA weights.
- Masked-LM models honour the length they were fine-tuned at.

### Security
- `train.py` never runs Python code from an `hf:` repository: transformers loads its tokenizer and model without remote code, and a model type that would need the repository's code is refused. It trains on the commit `lemmata download` fetched.

## [0.1.2] - 2026-12-16

### Added
- NVIDIA GPU inference: `--device cuda`, and `--device auto` picks Metal, then CUDA, then the CPU. Releases publish an x86_64 Linux CUDA 12 build (`lemmata-x86_64-unknown-linux-gnu-cuda12`), built in `nvidia/cuda:12.6.3-devel-ubuntu22.04` and checked to need nothing beyond glibc 2.34 (Amazon Linux 2023) and the CUDA 12 libraries. It needs NVIDIA driver 560 or newer. Build it from source with `RUSTFLAGS="--cfg lemmata_cuda" cargo build --release`.
- `install.sh` installs the CUDA 12 build on x86_64 Linux hosts with an NVIDIA driver and the CUDA 12 runtime, and the musl build when the CUDA build cannot load its libraries. `LEMMATA_CUDA=1` requires it, `LEMMATA_CUDA=0` skips it.
- `--gpu-batch N` scores N items per batched forward call on a GPU, in passes of at most 16,384 padded tokens, cut by sequence length, so a large batch of long inputs runs in several smaller passes. NLI checkpoints batch across items on a GPU too. The default stays 1: on Apple Metal batches ran slower, and on an NVIDIA L4 they were no faster.
- `lemmata gpu doctor` reports GPUs, driver, CUDA support, `uv`, the Hugging Face CLI and login, disks, and the EC2 instance, with training advice. `lemmata gpu setup` installs `uv`, puts the caches on a scratch disk (`.env.lemmata`), and downloads the PyTorch wheels.
- `lemmata finetune run` prepares, trains with `uv run train.py`, and verifies in one step. It picks CUDA wheels from the GPU it finds, reuses local base weights, passes `SIGTERM` on so `train.py` saves a checkpoint, and after a Spot interruption exits 75 with the resume command (`--s3-backup` copies checkpoints to S3).
- `train.py --check-cuda`, and `training_manifest.json` records the NVIDIA driver version.

### Changed
- `info`, `bench`, and `report` show the device. Decision cache entries are keyed by device, because CPU, Metal, and CUDA kernels round differently.
- Models and datasets download with `hf`, else `huggingface-cli`, else `uvx --from huggingface_hub hf`, so a host with only `uv` needs no `pip install`.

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

[0.3.1]: https://github.com/arvarik/lemmata/releases/tag/v0.3.1
[0.3.0]: https://github.com/arvarik/lemmata/releases/tag/v0.3.0
[0.2.0]: https://github.com/arvarik/lemmata/releases/tag/v0.2.0
[0.1.5]: https://github.com/arvarik/lemmata/releases/tag/v0.1.5
[0.1.4]: https://github.com/arvarik/lemmata/releases/tag/v0.1.4
[0.1.3]: https://github.com/arvarik/lemmata/releases/tag/v0.1.3
[0.1.2]: https://github.com/arvarik/lemmata/releases/tag/v0.1.2
[0.1.1]: https://github.com/arvarik/lemmata/releases/tag/v0.1.1
[0.1.0]: https://github.com/arvarik/lemmata/releases/tag/v0.1.0
