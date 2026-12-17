# Phase 1: Release Reliability, Green Security Audit, and Dependency Upgrades (`v0.1.1`)

**Goal**: Make `lemmata`'s release pipeline, standalone installer, Security Audit badge, and dependency tree 100% healthy and verified in CI, then cut `v0.1.1` so PR #36, PR #37, and these fixes are immediately downloadable on macOS and Linux/AWS.

---

## 1. Root-Cause Diagnosis (Verified Against Live Repo & GitHub Actions)

### A. Why Release & Install Are Broken
1. **`install.sh` 404 checksum bug**:
   - [`.github/workflows/release.yml`](../../.github/workflows/release.yml) invokes `taiki-e/upload-rust-binary-action@v1` with `archive: $bin-$target` and `checksum: sha256`, which uploads `lemmata-<target>.tar.gz` and **`lemmata-<target>.sha256`**.
   - [`install.sh`](../../install.sh) lines 97–98 request `CHECKSUM_FILE="${TARBALL}.sha256"` (`lemmata-<target>.tar.gz.sha256`), which **404s on every platform**. Live `v0.1.0` download stats confirm 0 downloads for every `.sha256` asset.
2. **Linux glibc incompatibility on AWS GPU boxes**:
   - `release.yml` compiles `x86_64-unknown-linux-gnu` on `ubuntu-latest` (migrating to Ubuntu 24.04/26 with glibc 2.39+), while `install.sh` hardcodes `OS_TARGET="unknown-linux-gnu"`. On AWS Deep Learning AMIs (Ubuntu 22.04 glibc 2.35) and Amazon Linux 2023 (glibc 2.34), dynamically linked binaries fail with `GLIBC_2.3x not found`.
   - `aarch64-unknown-linux-musl` is missing from the release matrix (needed for AWS Graviton / ARM64 boxes).
3. **Failed `v0.1.0` workflow & dead `crates.io` job**:
   - `v0.1.0` run `39096886568` failed in `publish-crate` (`error: crate lemmata@0.1.0 already exists on crates.io index`, owned by an unrelated project). PR #36 gated it behind `vars.CARGO_PUBLISH_ENABLED == 'true'`, leaving dead workflow code.
   - `v0.1.0` predates PR #36 and PR #37 (`dataset`, `finetune`, `experiment`), and [`CHANGELOG.md`](../../CHANGELOG.md) stops at `v0.1.0`.

### B. Why the Security Audit Badge Is Red
- [`.github/workflows/audit.yml`](../../.github/workflows/audit.yml) runs `cargo audit --deny warnings`.
- Latest run (`49384552473`) failed on a single yanked transitive dependency:
  ```text
  Crate:     pin-project-lite
  Version:   0.2.17
  Warning:   yanked
  ```
  Pulled via `tracing 0.1.44` → `candle-metal-kernels` / `candle-transformers` `0.11.1`. Fixed in `pin-project-lite 0.2.19`.
- Furthermore, `audit.yml` only triggers on `push`/`pull_request` when `Cargo.toml` or `Cargo.lock` changes plus weekly Monday cron, so badge failures only show up after a weekly schedule unless audited proactively.

### C. Dependency State
- **Dependabot PR #42** (open): bumps 6 direct Rust deps (`clap 4.6.7→4.6.10`, `clap_complete 4.6.11→4.6.12`, `serde 1.0.229→1.0.230`, `serde_json 1.0.154→1.0.157`, `anyhow 1.0.104→1.0.105`, `sha2 0.11.1→0.11.3`).
- **57 lockfile updates** available via `cargo update` (including `pin-project-lite 0.2.17→0.2.19`, `ahash`, `crc32fast`, `getrandom`, `libc`, `memmap2`, `regex`, `tracing`, `zerocopy`, `zip 9.6.1→9.7.3`).
- **Major direct bump**: `tokenizers 0.23.2 → 1.0.0` (keep `default-features = false, features = ["fancy-regex"]` to avoid C++ `onig`/`esaxx` static-linking failures on `musl`).
- **MSRV constraint**: `zip 9.9.0` requires Rust `1.89` vs current `rust-version = "1.88.0"` in `Cargo.toml`.
- **Python training deps** in [`src/finetune/templates/train.py`](../../src/finetune/templates/train.py): currently pinned to `torch>=2.6.0,<2.9.0`, `transformers>=4.49.0,<5.0.0`, `peft>=0.14.0,<0.19.0`, `safetensors>=0.5.0`, `accelerate>=1.3.0`, `huggingface-hub>=0.28.0`.

---

## 2. Implementation Plan

### Step 1.1 — Fix `install.sh`
File: [`install.sh`](../../install.sh)
1. **Fix checksum filename**: Change `CHECKSUM_FILE="${TARBALL}.sha256"` to `CHECKSUM_FILE="${BINARY_NAME}-${TARGET}.sha256"`. Also guard checksum verification so missing `sha256sum`/`shasum` fails unless `--allow-insecure-no-checksum` is explicitly set (or fails loudly instead of silently succeeding).
2. **Default Linux to static `musl`**:
   - Set `OS_TARGET="unknown-linux-musl"` for both `x86_64` and `aarch64` Linux so the binary runs identically across Ubuntu 20/22/24/26, Amazon Linux 2023, Debian, and Alpine with zero glibc mismatch.
   - Add an env override `LEMMATA_TARGET` (and reserve `LEMMATA_CUDA=auto|1|0` hook for Phase 2's CUDA-12 binary selection) so advanced users or CI can pin any target explicitly.
3. **Resilient version resolution**: Keep redirect-based latest tag lookup, and add fallback to GitHub API (`https://api.github.com/repos/arvarik/lemmata/releases/latest`) if redirect header parsing returns empty under unusual proxies.
4. **Atomic install**: Write extracted binary to `${DEST_PATH}.tmp.$$` before `mv` to avoid ETXTBSY when upgrading `lemmata` in-place while running.

### Step 1.2 — Harden `.github/workflows/release.yml`
File: [`.github/workflows/release.yml`](../../.github/workflows/release.yml)
1. **Remove the dead `publish-crate` job** completely (lines 138–164), since `lemmata` on crates.io is owned externally.
2. **Update release target matrix**:
   - `x86_64-unknown-linux-musl` (`ubuntu-latest`) — default Linux x86_64 CPU binary
   - `aarch64-unknown-linux-musl` (`ubuntu-latest` via cross/musl or `ubuntu-24.04-arm`) — default Linux ARM64 CPU binary
   - `x86_64-unknown-linux-gnu` (`ubuntu-22.04` or `ubuntu-latest`) — optional gnu artifact for `cargo-binstall` / glibc environments
   - `aarch64-unknown-linux-gnu` (`ubuntu-latest`)
   - `x86_64-apple-darwin` (`macos-latest`)
   - `aarch64-apple-darwin` (`macos-latest`)
   *(Phase 2 adds `x86_64-unknown-linux-gnu-cuda12` into this same workflow.)*
3. **Verify provenance attestation paths**: Ensure `steps.upload.outputs.tar` is non-empty and attested for every matrix artifact, and keep the minimal distroless static GHCR image (`ghcr.io/arvarik/lemmata:${TAG}` + `:latest`).
4. **Verify `cargo-binstall` metadata** in `Cargo.toml`: Confirm `pkg-url` matches `lemmata-<target>.tar.gz` across all targets.

### Step 1.3 — Add Release & Installer Smoke Test in `.github/workflows/ci.yml`
File: [`.github/workflows/ci.yml`](../../.github/workflows/ci.yml)
Add a fast `release-smoke` job on `ubuntu-latest`:
1. Build the `x86_64-unknown-linux-musl` release binary (`--locked`) and verify with `file` / `ldd` that it is **statically linked** (no dynamic `libc.so.6` dependency).
2. Package it into a temporary tarball matching `taiki-e/upload-rust-binary-action`'s exact layout (`lemmata-x86_64-unknown-linux-musl.tar.gz` + `lemmata-x86_64-unknown-linux-musl.sha256`).
3. Serve the archive locally via `python3 -m http.server` (or `LEMMATA_DOWNLOAD_BASE` override in `install.sh`), run `sh install.sh` into a temp `BIN_DIR`, and assert:
   - SHA-256 verification succeeds (and a corrupted checksum fails with non-zero exit).
   - Installed binary runs `lemmata --version` and `lemmata --help`.
4. Validate shell syntax with `sh -n install.sh` (and `shellcheck` if available on runner).

### Step 1.4 — Upgrade Dependencies & Turn Security Audit Green
Files: [`Cargo.toml`](../../Cargo.toml), [`Cargo.lock`](../../Cargo.lock), [`.github/workflows/audit.yml`](../../.github/workflows/audit.yml), [`src/finetune/templates/train.py`](../../src/finetune/templates/train.py), [`README.md`](../../README.md)

1. **Bump MSRV**: Update `rust-version = "1.89.0"` (or latest compatible MSRV required by upgraded crates) in `Cargo.toml` and update the Rust version badge in `README.md`.
2. **Direct Rust dependency upgrades** (superseding Dependabot PR #42 cleanly; close PR #42 once merged):
   - Update `clap`, `clap_complete`, `serde`, `serde_json`, `anyhow`, `sha2` to latest patch/minor versions.
   - Evaluate and upgrade `tokenizers` from `0.23.2` → `1.0.0` (preserving `default-features = false, features = ["fancy-regex"]`):
     - Audit `tokenizers 1.0.0` changelog for breaking changes (e.g., error types, `Tokenizer::from_file`, `encode`, `get_vocab`, padding/truncation APIs).
     - Run full unit + integration tests AND native parity tests (`native_parity_test`, `eurobert_parity_test`, `neobert_parity_test`, `native_consistency_test`, `native_robustness_test`).
     - If `tokenizers 1.0.0` introduces any unresolved security/stability issue or incompatibility with `candle-transformers 0.11.1`, document the exact blocker and pin the highest safe `0.23.x`.
   - Run `cargo update` to resolve all transitive dependencies, specifically moving `pin-project-lite 0.2.17 → 0.2.19` and `zip 9.6.1 → 9.9.0`.
3. **Security audit verification & workflow hardening**:
   - Run `cargo audit --deny warnings` locally and verify **0 vulnerabilities and 0 warnings**.
   - Update `.github/workflows/audit.yml` so it runs on `push` to `main` (not only `Cargo.*` path filters) and on all PRs to `main`, plus weekly Monday schedule — ensuring the README Security Audit badge immediately turns green on merge and catches newly published advisories/yanks on every PR.
   - Audit all GitHub Actions references in `ci.yml`, `audit.yml`, and `release.yml` to verify every action is at its latest maintained major version.
4. **Python training dependency refresh (`src/finetune/templates/train.py`)**:
   - Check latest compatible PyTorch CUDA 12.6 / 12.8 (`torch`), `transformers`, `peft`, `safetensors`, `accelerate`, `huggingface-hub`, `sentencepiece`, `protobuf` versions and audit them for known CVEs (e.g., via `uvx pip-audit` or PyPA advisory DB).
   - Lift stale upper caps (`<2.9.0`, `<5.0.0`, `<0.19.0`) only after verifying `LayaDecisionModule`, `AutoModelForSequenceClassification`, `AutoModelForMaskedLM`, and `LoraConfig(use_rslora=..., use_dora=...)` pass `--dry-validate` and `--smoke-test --cpu`.
   - Fix `train.py` ARM64 Linux PyTorch wheel marker so ARM64 CUDA boxes don't silently resolve CPU wheels.
5. **Housekeeping & Release Prep**:
   - Update `CHANGELOG.md` with `[0.1.1]` covering PR #36, PR #37 (`dataset`, `finetune`, `experiment`), release/installer fixes, security audit fix, and dependency upgrades.
   - Bump `Cargo.toml` version `0.1.0 → 0.1.1`.
   - Fix minor CLI doc drift (`download --all` help says 7 checkpoints instead of 8).

---

## 3. Verification & Release Checklist (`v0.1.1`)

- [ ] `cargo fmt --all --check` passes.
- [ ] `cargo clippy --workspace --all-targets --all-features -- -D warnings` passes.
- [ ] `RUSTDOCFLAGS=-Dwarnings cargo doc --no-deps --all-features` passes.
- [ ] `cargo test --workspace --all-targets --locked` passes (macOS + Linux in CI).
- [ ] `cargo audit --deny warnings` exits 0 locally and in GitHub Actions `Security Audit`.
- [ ] `release-smoke` CI job passes (`musl` static check + `install.sh` end-to-end download/checksum/extract/exec test).
- [ ] `python3 src/finetune/templates/train.py --help` and `uv run` smoke test pass with refreshed Python deps.
- [ ] Merge PR to `main`, verify CI + Security Audit badges are both **green** on `main`.
- [ ] Tag `v0.1.1` (exact format `vX.X.X`), verify every job in `Release` workflow succeeds (all 6 tarballs + `.sha256` + SLSA attestations + GHCR image), then verify `curl -fsSL https://raw.githubusercontent.com/arvarik/lemmata/main/install.sh | sh` works on both macOS and Linux.
