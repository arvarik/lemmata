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

- **Model files.** lemmata loads weights only from `model.safetensors`, through a memory map, plus JSON configs and `tokenizer.json`. Safetensors holds only tensors, so loading a checkpoint does not run code. lemmata never runs the Python files that ship with some checkpoints (for example `rl_agent_api.py`), and neither does `train.py`: it refuses a tokenizer that names some (`auto_map`). NeoBERT cannot train without two modules of its repository, so `train.py` takes them from the Hub, at a commit and with SHA-256 values that it names itself, and never from the model's folder. A crafted model or tokenizer file that crashes lemmata, reads outside its file, or runs code is a vulnerability.
- **Downloads.** `lemmata` downloads models over HTTPS from `huggingface.co` (or `HF_ENDPOINT`) with a built-in client. It reads your token from `HF_TOKEN`, `$HF_HOME/token`, or `~/.cache/huggingface/token`, sends it to that host only, and stores no credentials. It fetches safetensors, JSON, and tokenizer files, never code or pickles, and checks sizes and SHA-256 values. Hub datasets still use the Hugging Face CLI.
- **Network data.** lemmata sends your data to a teacher or to a rented GPU that you choose (below), and to no other service. `lemmata models push --yes` uploads a fine-tuned model with its training manifest and its schema to the Hub repository that you name. `finetune run --wandb`, which is off by default, sends the metrics and the training settings of that run to Weights & Biases, and no texts and no labels. lemmata does not open a listening port.
- **Teachers.** `lemmata teacher label` and `teacher round` send the text of the queued items, and for `--audit-val` the text of gold val items (never their labels), to the teacher you name. That is a provider (`bedrock:`, `anthropic:`, `openai:`, `gemini:`, or an OpenAI-compatible `vllm:`/`openai-compat:` server) through the embedded `teacher.py`, which `uv` runs, or your own `--teacher-cmd`. Credentials come only from the environment or the provider's standard credential chain (the AWS chain, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY`), and are never printed or written. A custom server URL gets `TEACHER_API_KEY`, never `OPENAI_API_KEY`, and a URL that carries a user, password, query, or fragment is refused. A teacher command or URL is recorded only as a SHA-256 prefix. A teacher's answers are untrusted input: each one is checked against the schema and `--min-teacher-confidence` before it is written, the audit stops labelling below `--min-teacher-val-acc`, and a model trained on teacher rows replaces the current one only if it does not regress on gold val. Val, cal, and test stay gold: a teacher row in any of them is refused, and no item from a split is ever queued. The teacher commands refuse a split written with other `--trajectory-format`/`--preprocessor` flags than theirs, so a pool row is always compared with its split copy in the same form. A teacher row that repeats a val, cal, or test item is dropped by `refresh` and refused by `finetune prepare`. `--max-teacher-usd` counts the cost each answer reports, across reruns. A way to get a split's labels, or a teacher's label for a split row, into training is a vulnerability.
- **Rented GPUs.** `finetune run --provider aws` sends the bundle (the schema and the train, val, and cal rows, never the test split) to a bucket in your own AWS account, and trains on an EC2 instance there.
  - Your credentials stay here. lemmata runs the `aws` program as you, with argument lists and never through a shell. It never writes your credentials to a file, a log, or an error message, and never sends them to the instance.
  - Nothing can connect to the instance: its security group has no inbound rule and lets only HTTPS out. IMDSv2 is required, with a hop limit of 1. `attach` uses an AWS Session Manager session.
  - Its role may only open such a session, and read, write, and delete objects under lemmata's prefix in one bucket. It cannot read parameters (`ssm:GetParameter*`), as the AWS policy `AmazonSSMManagedInstanceCore` would allow. The jobs under one prefix can read each other's files.
  - With `provider aws init --no-role`, the instance has no credentials. It gets signed links, one per object and method, which end 10 minutes after its time limit. Its user data holds two of them, and lemmata deletes the script with the others when the job has started. Whoever has a link can use it until it ends.
  - `HF_TOKEN` leaves this machine only with `--send-hf-token`: as an encrypted object that is deleted as soon as the instance has read it, never in the user data, a log, or a command line. A bucket that keeps old versions is refused for it, and also one of which AWS does not say it.
  - The first command of the instance powers it off at its time limit, and that terminates it. If the instance is still on 10 minutes later, the `finetune run` that waits for it terminates it, and so does `gc`. `kill` and `gc` stop only instances with the tag `ManagedBy=lemmata`.
  - What comes back is untrusted input. The artifacts are unpacked only when the hash is the one that the worker reported, they hold nothing but files and directories, and no name leads out of their directory. The five-layer verification runs here. A terminal shows the text of an instance without its control characters.
  - A way for a bundle, a job name, or an answer of an instance to run a command on your machine, or to reach a file outside its run directory, is a vulnerability.
- **External trainers.** For a base that is too large for `train.py`, `finetune run` and a bundle's `run_external.sh` install and start Axolotl or NVIDIA NeMo AutoModel, at versions that lemmata pins. They run as you, and not in a sandbox.
  - Their configs turn off the Python code of model repositories, and lemmata refuses a base that needs it. Only your own `--trainer-cmd` may run such code, and only with `--trust-remote-code`.
  - The two built-in trainers, and a command with `--trust-remote-code`, start without the cloud, API, and Hugging Face keys of your environment, and with the Hugging Face client offline. The code of a model can still read your files, so read it first, and use a host without credentials and without other data. A command without that flag gets your whole environment.
  - With `--provider aws`, a `--trainer-cmd` runs as root on the rented machine, and can use what that machine may use: every file under lemmata's prefix in the bucket. `--trust-remote-code` is refused there.
  - A way for a base, a dataset, or a value in a bundle to run code without `--trust-remote-code` is a vulnerability.
- **Commands you give.** `--teacher-cmd`, `--trainer-cmd`, and `--preprocessor` run the command you pass with `sh -c`, as you. A climb plan, a dataset, or a checkpoint never supplies one: a plan that sets a hook or a path is refused.
- **Training checkpoints.** `train.py` resumes from `checkpoints/last/trainer_state.pt` with `torch.load(weights_only=True)`, so a planted checkpoint cannot run code when training resumes.
- **Decision receipts.** lemmata signs receipts with HMAC-SHA256 and chains them by hash. The key comes from `LEMMATA_ATTEST_KEY` or `--attest-key`. A key on the command line stays in your shell history, so use the environment variable. A way to forge or reorder receipts without the key is a vulnerability.

Out of scope: wrong or low-confidence classifications. Those are model accuracy issues, so report them as normal issues.

## Verifying Release Artifacts

All official `lemmata` release archives are built on GitHub Actions and signed with cryptographic SLSA build provenance attestations. You can verify any downloaded release archive using the GitHub CLI:

```sh
gh attestation verify lemmata-<target>.tar.gz --repo arvarik/lemmata
```
