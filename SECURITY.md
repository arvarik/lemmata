# Security Policy

## Supported Versions

Only the latest release version of `lemmata` receives security updates and patches.

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report them privately via [GitHub Private Vulnerability Reporting](https://github.com/arvarik/lemmata/security/advisories/new). You will receive an acknowledgment within 48 hours and a timeline for remediation once triaged.

## Security Model

These are the trust boundaries that lemmata relies on. A report that breaks one of them is in scope.

- **Model files.** lemmata loads weights only from `model.safetensors`, through a memory map, plus JSON configs and `tokenizer.json`. Safetensors holds only tensors, so loading a checkpoint does not run code. lemmata never runs the Python files that ship with some checkpoints (for example `rl_agent_api.py`). A crafted model or tokenizer file that crashes lemmata, reads outside its file, or runs code is a vulnerability.
- **Downloads.** `lemmata` downloads models over HTTPS from `huggingface.co` (or `HF_ENDPOINT`) with a built-in client. It reads your token from `HF_TOKEN`, `$HF_HOME/token`, or `~/.cache/huggingface/token`, sends it to that host only, and stores no credentials. It fetches safetensors, JSON, and tokenizer files, never code or pickles, and checks sizes and SHA-256 values. Hub datasets still use the Hugging Face CLI.
- **Network data.** lemmata sends your data to a teacher you choose (below), and to no other service. `lemmata models push --yes` uploads a fine-tuned model with its training manifest and its schema to the Hub repository that you name. lemmata does not open a listening port.
- **Teachers.** `lemmata teacher label` and `teacher round` send the text of the queued items, and for `--audit-val` the text of gold val items (never their labels), to the teacher you name. That is a provider (`bedrock:`, `anthropic:`, `openai:`, `gemini:`, or an OpenAI-compatible `vllm:`/`openai-compat:` server) through the embedded `teacher.py`, which `uv` runs, or your own `--teacher-cmd`. Credentials come only from the environment or the provider's standard credential chain (the AWS chain, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`), and are never printed or written. A custom server URL gets `TEACHER_API_KEY`, never `OPENAI_API_KEY`, and a URL that carries a user, password, query, or fragment is refused. A teacher command or URL is recorded only as a SHA-256 prefix. A teacher's answers are untrusted input: each one is checked against the schema and `--min-teacher-confidence` before it is written, the audit stops labelling below `--min-teacher-val-acc`, and a model trained on teacher rows replaces the current one only if it does not regress on gold val. Val, cal, and test stay gold: a teacher row in any of them is refused, and no item from a split is ever queued. The teacher commands refuse a split written with other `--trajectory-format`/`--preprocessor` flags than theirs, so a pool row is always compared with its split copy in the same form. A teacher row that repeats a val, cal, or test item is dropped by `refresh` and refused by `finetune prepare`. `--max-teacher-usd` counts the cost each answer reports, across reruns. A way to get a split's labels, or a teacher's label for a split row, into training is a vulnerability.
- **Commands you give.** `--teacher-cmd` and `--preprocessor` run the command you pass with `sh -c`, as you. A climb plan, a dataset, or a checkpoint never supplies one: a plan that sets a hook or a path is refused.
- **Training checkpoints.** `train.py` resumes from `checkpoints/last/trainer_state.pt` with `torch.load(weights_only=True)`, so a planted checkpoint cannot run code when training resumes.
- **Decision receipts.** lemmata signs receipts with HMAC-SHA256 and chains them by hash. The key comes from `LEMMATA_ATTEST_KEY` or `--attest-key`. A key on the command line stays in your shell history, so use the environment variable. A way to forge or reorder receipts without the key is a vulnerability.

Out of scope: wrong or low-confidence classifications. Those are model accuracy issues, so report them as normal issues.

## Verifying Release Artifacts

All official `lemmata` release archives are built on GitHub Actions and signed with cryptographic SLSA build provenance attestations. You can verify any downloaded release archive using the GitHub CLI:

```sh
gh attestation verify lemmata-<target>.tar.gz --repo arvarik/lemmata
```
