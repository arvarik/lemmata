# Datasets, Schemas, Taxonomies, and Trajectories

Detailed reference for `lemmata dataset`, `lemmata schema`, `lemmata taxonomy`, extended question types (`rank`, `span`, `extract`), and agent trajectory serialization (`--trajectory-format`, `--preprocessor`).

## Dataset Lifecycle (`lemmata dataset`)

`lemmata dataset` canonicalizes raw files or Hugging Face datasets into `DataItem` JSONL (`import`), audits and repairs data flaws (`doctor`), builds leakage-safe splits (`split`), and runs 5-stage preflight verification (`verify`). All four commands stream row by row and parallelize across CPU cores so datasets up to 1 GB run cleanly within bounded memory.

```bash
# 1. Import raw CSV/TSV/JSONL/Parquet (or --hf <dataset>) keeping slice metadata out of encoder text
lemmata dataset import \
  --file data/feedback_dataset.csv \
  --schema schema/questions.json \
  --text-col text \
  --meta-cols region,channel \
  --drop-empty \
  --output data/canonical.jsonl

# 2. Repair broken encoding, label typos, and 1-based scores; emit standalone HTML report
lemmata dataset doctor \
  --file data/canonical.jsonl \
  --schema schema/questions.json \
  --fix --out data/clean.jsonl \
  --html-out runs/doctor.html

# 3. Deterministic 70/10/10/10 splits with template-masked + MinHash LSH grouping and manifest
lemmata dataset split \
  --file data/clean.jsonl \
  --schema schema/questions.json \
  --out-dir splits \
  --seed 42

# 4. 5-stage preflight: label bijection, noise ceilings, sample floors, leakage, and token budgets
lemmata dataset verify --split-dir splits --schema schema/questions.json -c english
```

### Supported Input Formats and Conventions

- **Formats:** `.jsonl`, `.ndjson`, `.json` (array, object, or `rows`/`data`/`items`/`records` list), `.csv`, `.tsv`, `.parquet`, plain text, or a directory of files. All non-Parquet formats also read `.gz` and `.zst`. Windows-1252 is read with a warning; UTF-16 fails with conversion instructions.
- **Hugging Face imports (`--hf`):** official upstream splits stay separated so test rows never mix into train.
- **Leakage groups:** `dataset split` writes each row's cluster identifier to `metadata.leakage_group_id` (grouping exact duplicates, near duplicates, and `--group-col` entities). Downstream commands (`eval`, `compare`, `conformal`, `defer`, `ood`) read `metadata.leakage_group_id` so multiple wordings of one case count as a single independent unit.
- **Label columns:** `ground_truth`, `target`, `label`, and per schema question `gt_<q>`, `label_<q>`, `target_<q>`, or bare `<q>`. Label columns are never passed to the model as input text. Unrecognized values for a question are omitted from metrics with a warning count.
- **Row IDs:** read from `id` or `item_id`; duplicate IDs receive `#1`, `#2`, etc.
- **Text cleaning (`dataset import`):** `--strip-html`, `--strip-invisible`, `--normalize-nfkc`, and `--clean-email`. Apply the same cleaning at inference time.
- **Temporal splits:** `dataset split --time-col created_at` places earliest rows in `train` and latest in `test`, keeping near-duplicate groups whole in the split of their latest row.
- **Strict mode:** `dataset import --strict` and `dataset split --strict` abort on unreadable rows, bad labels, or empty splits without writing partial output.

## Data Auditing and Repair (`lemmata dataset doctor`)

`dataset doctor` inspects any dataset without modifying the input file. With `--fix --out <FILE>`, it writes a repaired copy plus `doctor_report.json` recording every row, rule, before/after value, and SHA-256 digest. Add `--html-out <FILE>` for an offline HTML report (add `--html-examples` to include row text diffs and suspicious-label excerpts; omitted by default for safe sharing).

- **Safe automatic repairs:** invalid UTF-8, mojibake accents, invisible characters, non-NFC Unicode, bare `NaN` in JSON, empty rows, duplicate IDs, label casing/whitespace/punctuation/<=2-edit typos, and 1-based scores (only when the top level occurs and `0` does not).
- **Human-decided issues:** exact-text label conflicts write to `conflicts.jsonl` unless `--resolve-conflicts majority|drop|newest` or `--interactive` decides. Unmatched labels, out-of-range scores, and near-duplicate conflicts remain and are reported.
- **Leaky columns:** columns predictive of the label are reported; `--drop-leaky-cols` moves them into `metadata` so the encoder never reads them.
- **Agent trajectory health:** checks empty/truncated turns, orphan tool calls or tool results, tool-output token share, error-turn rate, and turn-count percentiles (`p50`/`p95`/max).
- **Test-split protection:** never modifies a test split (identified by filename `test.jsonl`, path, SHA-256, or `dataset_manifest.json`). Pass `--allow-test-read-only` to audit a test split read-only.

```bash
# Detect likely mislabels via cross-validated probes (samples automatically above 100k rows)
lemmata dataset doctor --file data/canonical.jsonl --schema schema/questions.json \
  -c multilingual --find-label-errors --fix --out data/clean.jsonl --html-out runs/doctor.html

# Compare drift between two datasets (label TV/chi-square, length KS/PSI, embedding MMD)
lemmata dataset doctor --file splits/train.jsonl --schema schema/questions.json \
  -c multilingual --compare-to data/last_week.jsonl
```

`--find-label-errors` writes `suspected_mislabels.jsonl` sorted most-suspicious first, keeping near-duplicates and `--group-col` groups out of the probe fit for each scored row. Labels remain untouched until you review with `--interactive` or filter with `--drop-label-errors <SCORE>` (train splits only).

## Question Schemas (`lemmata schema`)

A schema is a JSON object mapping question IDs to question definitions (`choice`, `score`, `noul`, and for fine-tuned `--direct-head` models also `rank`, `span`, and `extract`).

```bash
# Infer a draft schema from labelled tabular or JSONL data
lemmata schema infer --data data/feedback_dataset.csv --text-col text --output schema/inferred_schema.json

# Optional LLM-written question and option descriptions (sends up to 5 excerpts of 300 chars per option)
lemmata schema infer --data data/feedback_dataset.csv --text-col text --output schema/inferred_schema.json \
  --llm anthropic:claude-opus-5-6 --max-llm-usd 0.50

# Validate option token counts against checkpoint head budgets (192 english, 256 multilingual)
lemmata schema validate schema/questions.json --checkpoint english

# Trim verbose descriptions to fit a token budget (requires model tokenizer)
lemmata schema optimize --schema schema/questions.json --checkpoint english --output schema/questions_optimized.json --diff
```

### Question Types (`choice`, `score`, `noul`) and Abstention (`allow_abstain`)

Each question entry specifies `"type"` and `"instructions"`. `choice` defines `"criteria"` as a label-to-description map (or array of labels), `score` defines `"criteria"` as an ordered array of rubric descriptions (`0..K-1`), and `noul` omits `"criteria"` (boolean `true`/`false`). Add `"allow_abstain": true` to a `choice` question so the model can explicitly decline to decide:

```json
{
  "department": {
    "type": "choice",
    "instructions": "Which department answers this ticket?",
    "criteria": {"billing": "invoices and refunds", "technical": "bugs and outages"},
    "allow_abstain": true
  },
  "urgency": {
    "type": "score",
    "instructions": "Rate ticket urgency from 0 (low) to 2 (critical).",
    "criteria": ["Low priority", "Normal priority", "Critical outage"]
  },
  "needs_human": {
    "type": "noul",
    "instructions": "Does this ticket require human escalation?"
  }
}
```

This appends an `abstain` option (unless you define one). Label unanswerable training rows with `"abstain"`. Answers include `abstain_prob` and `abstained`; `defer` and `classify --escalate-only` escalate abstentions before checking the risk threshold.

### Rankings, Spans, and Record Extraction (`rank`, `span`, `extract`)

These three types require a model fine-tuned with `--direct-head` and can coexist in the same schema as `choice`, `score`, and `noul`:

```json
{
  "best_tool": {
    "type": "rank",
    "instructions": "Rank the tools by how well they fit the request",
    "candidates_field": "candidates",
    "top_k": 5
  },
  "names": {
    "type": "span",
    "instructions": "Find the names",
    "unit": "token",
    "labels": ["person", "place"]
  },
  "root_cause": {
    "type": "span",
    "instructions": "Find the turn where the failure began",
    "unit": "turn",
    "labels": ["cause"]
  },
  "invoice": {
    "type": "extract",
    "fields": {
      "invoice_id": {"kind": "span", "pattern": "^INV-[0-9]+$"},
      "amount": {"kind": "span", "value_type": "number"},
      "currency": {"kind": "enum", "options": ["USD", "EUR", "GBP"]},
      "is_duplicate": {"kind": "bool"}
    }
  }
}
```

| Type | `ground_truth` Format | Reported Metrics |
|---|---|---|
| `rank` (reads `metadata.<candidates_field>`) | Winning ID (`"mail"`), ranked list (`["mail", "web"]`), or graded map (`{"mail": 2, "web": 1}`) | `ndcg@k`, `recall@k` (`k=1,3,5,10`), `mrr`, `map` |
| `span` (`unit: "token"`) | `[{"start": 14, "end": 42, "label": "person"}]` (UTF-8 byte offsets) or `[]` | `exact_f1`, `exact_precision`, `exact_recall`, `char_overlap_f1` |
| `span` (`unit: "turn"`, requires `--trajectory-format`) | `[{"turn_id": "T07", "label": "cause"}]` or `[]` | `turn_f1`, `turn_precision`, `turn_recall` |
| `extract` | Field map `{"invoice_id": "INV-7", "amount": 12.5}` (`null`/absent = not present) | `exact_match.<field>`, `full_record_match`, `null_f1` |

```bash
lemmata finetune run -c modernbert-nli --direct-head --train train.jsonl --val val.jsonl \
  --schema schema.json --out runs/invoices
lemmata eval -c modernbert-nli --adapter runs/invoices/artifacts --file test.jsonl --schema schema.json
```

- `dataset import`, `dataset split`, and `dataset doctor --fix` adjust UTF-8 byte offsets when cleaning text, stopping if a span no longer aligns.
- Supported commands for `rank`/`span`/`extract`: `schema validate`, `dataset import`, `dataset split`, `finetune`, `models push`, `classify`, and `eval`. Other commands (`compare`, `climb`, `dataset doctor`) refuse schemas containing these types.

## Label Taxonomies (`lemmata taxonomy`)

Classifies coarse-to-fine label trees (up to 10 levels) using beam search (`--beam`, default 2) ranked by path probability product:

```bash
lemmata taxonomy show --schema schema/banking_hierarchy.json
lemmata taxonomy run --schema schema/banking_hierarchy.json --file data/banking_tickets.jsonl --beam 2
```

### Training and Evaluating a Taxonomy

Labels use either path strings (`"label": "cards/lost_or_stolen"`) or level maps (`"ground_truth": {"coarse": "cards", "fine": "lost_or_stolen"}`, followed by `level_2`, `level_3`, ...):

```bash
lemmata dataset split --file data/banking.jsonl --schema schema/banking_hierarchy.json --out-dir splits
lemmata finetune run --split-dir splits --schema schema/banking_hierarchy.json -c english --out runs/banking
lemmata taxonomy eval --schema schema/banking_hierarchy.json --file splits/test.jsonl -c english --adapter runs/banking/artifacts
```

- Every `--schema` flag except `schema optimize` accepts a taxonomy file.
- `finetune run` trains each row only on the nodes along its path and shares row weight across depths (override with `--taxonomy-depth-weights 2,1`).
- `taxonomy eval` reports hierarchical precision, recall, F1, exact full-path accuracy, and per-depth accuracy.
- Any taxonomy node may set `"allow_abstain": true`.

## Agent Trajectories and Preprocessors

Two global flags apply wherever `lemmata` reads items (also via `LEMMATA_TRAJECTORY_FORMAT`, `LEMMATA_MAX_TOOL_CHARS`, and `LEMMATA_PREPROCESSOR`):

- `--trajectory-format turns|compact|errors-focused`: renders `messages`, `turns`, `steps`, or `trajectory` arrays (OpenAI `tool_calls`, Anthropic `tool_use`/`tool_result`, or `{role, content, error}` steps) into indexed turns such as `[T03 TOOL:bash ERR] ...`.
  - `turns`: preserves original turn text.
  - `compact`: collapses whitespace and formats tool calls as `name(args)`.
  - `errors-focused`: keeps error turns intact and trims non-error tool output to 25% of `--max-tool-chars` (default 2000; `0` keeps all).
- `--preprocessor "<cmd>"`: runs after trajectory serialization, piping `DataItem` JSONL through stdin/stdout (preserving row IDs and order; only `state` and `evidence_units` may change). Invoke the script directly (`./redact.py` rather than `python3 redact.py`) so its file bytes are included in the SHA-256 provenance digest recorded in manifests and the decision cache.

```bash
lemmata classify --file runs.jsonl --schema schema/outcome.json --trajectory-format errors-focused --max-tool-chars 1000
lemmata finetune prepare --split-dir splits --schema schema/outcome.json --trajectory-format turns --preprocessor ./redact.py
lemmata compare --paired --base english --candidate runs/ft_latest/artifacts --split-dir splits --schema schema/outcome.json \
  --trajectory-format turns --preprocessor ./redact.py
```

Pass the same `--trajectory-format` and `--preprocessor` flags across split creation, fine-tuning, and evaluation so leakage checks and cached decisions stay consistent.
