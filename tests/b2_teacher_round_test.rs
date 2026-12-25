//! Package B2 acceptance & regression tests:
//! 1. Training hyperparameter flags (`--epochs`, `--lora-rank`, `--lr`, `--lr-head`) on `teacher round`
//!    including bounds validation, pass-through into the fine-tuning bundle, and round JSON recording.
//! 2. AWS remote training in `teacher round --provider aws` (deterministic mock-`aws` stand-in,
//!    budget enforcement, `--detach` refusal, `--no-role` presigned links, 5-layer artifact
//!    verification, gold val evaluation, and promotion gating).
//! 3. Diversity-aware selection in `teacher select` and `teacher round` (near-duplicate clusters,
//!    `leakage_group_id` grouping + small-pool backfill, `--no-diverse`, `--max-similarity`,
//!    `--limit`, determinism, and zero-leakage / atomic write invariants).

use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const SCHEMA: &str = r#"{"dept": {"type": "choice", "instructions": "Which team should handle this ticket?", "criteria": {"billing": "invoices, payments, refunds", "technical": "bugs, crashes, outages"}}}"#;

fn unique_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "lemmata_b2_{tag}_{}_{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        Self(unique_temp_dir(tag))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

fn lemmata_mock(dir: &Path, args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_lemmata"));
    let path = std::env::var("PATH").unwrap_or_default();
    cmd.current_dir(dir)
        .env("PATH", format!("{}:{path}", dir.join("bin").display()))
        .env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .env("UV_OFFLINE", "1")
        .env_remove("LEMMATA_TRAJECTORY_FORMAT")
        .env_remove("LEMMATA_PREPROCESSOR")
        .args(args)
        .output()
        .unwrap()
}

fn assert_ok(out: &Output) {
    assert!(
        out.status.success(),
        "lemmata failed (status={:?})\nstdout:\n{}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

fn write_jsonl(path: &Path, rows: &[Value]) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    let text: String = rows.iter().map(|r| format!("{r}\n")).collect();
    std::fs::write(path, text).unwrap();
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

fn read_json(path: &Path) -> Value {
    serde_json::from_str(
        &std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
    )
    .unwrap()
}

fn gold(id: &str, text: &str, dept: &str) -> Value {
    json!({"id": id, "state": {"text": text}, "ground_truth": {"dept": dept}, "source_uri": "test"})
}

fn pool_row(id: &str, text: &str) -> Value {
    json!({"id": id, "state": {"text": text}, "source_uri": "test"})
}

fn write_basic_splits(dir: &Path) {
    std::fs::write(dir.join("schema.json"), SCHEMA).unwrap();
    let splits = dir.join("splits");
    write_jsonl(
        &splits.join("train.jsonl"),
        &[
            gold(
                "tr1",
                "My invoice shows a late fee I did not expect at all",
                "billing",
            ),
            gold(
                "tr2",
                "The backend server crashes on startup with a panic",
                "technical",
            ),
        ],
    );
    write_jsonl(
        &splits.join("val.jsonl"),
        &[
            gold(
                "v1",
                "Please refund the duplicate payment on my credit card",
                "billing",
            ),
            gold(
                "v2",
                "The application crashes every time I open settings",
                "technical",
            ),
        ],
    );
    write_jsonl(
        &splits.join("cal.jsonl"),
        &[
            gold(
                "c1",
                "Update the subscription payment method before renewal",
                "billing",
            ),
            gold(
                "c2",
                "Database outage breaks login requests across regions",
                "technical",
            ),
        ],
    );
    write_jsonl(
        &splits.join("test.jsonl"),
        &[
            gold(
                "t1",
                "Cancel my annual billing subscription and send receipt",
                "billing",
            ),
            gold(
                "t2",
                "Fatal bug causes worker crash loop after deployment",
                "technical",
            ),
        ],
    );
}

/// Build the 20 near-duplicate high-uncertainty rows + 5 distinct medium-uncertainty rows pool.
///
/// In `LEMMATA_BACKEND=mock`:
/// - The 20 `dup_*` rows contain no billing/technical keywords -> defer_risk = 0.4875 (> 0.45,
///   flagged -> priority = 1.4875). Each varies 3 identifier words out of 16, giving ~0.73 char
///   5-gram Jaccard (below hard `near_dup_threshold = 0.85`) and 0.8125 normalized token similarity
///   (above default `max_similarity = 0.75`).
/// - The 5 `dist_*` rows are distinct topics with moderate confidence (1 keyword hit -> priority
///   strictly below the 20 `dup_*` rows).
fn write_clustered_pool(dir: &Path) {
    let mut pool = Vec::new();
    for i in 0..20 {
        let text = format!(
            "Account org{i:02} ticket ref{i:02}: scheduled portal synchronization task stalls after rotating partner credentials in zone{i:02}"
        );
        pool.push(pool_row(&format!("dup_{i:02}"), &text));
    }
    let distinct = [
        (
            "dist_0",
            "My card was charged twice for the annual subscription renewal",
        ),
        (
            "dist_1",
            "The mobile app crashes immediately after scanning a QR code",
        ),
        (
            "dist_2",
            "Please send a corrected VAT invoice for our October statement",
        ),
        (
            "dist_3",
            "Webhook relay drops outbound payloads during database failover outage",
        ),
        (
            "dist_4",
            "Customer asks for a partial refund on unused enterprise seats",
        ),
    ];
    for (id, text) in distinct {
        pool.push(pool_row(id, text));
    }
    // Also add a test row copy to ensure diversity selection never relaxes split zero-leakage!
    pool.push(pool_row(
        "leak_test",
        "Cancel my annual billing subscription and send receipt",
    ));
    write_jsonl(&dir.join("pool.jsonl"), &pool);
}

fn ids(rows: &[Value]) -> Vec<String> {
    rows.iter()
        .map(|r| r["id"].as_str().unwrap().to_string())
        .collect()
}

// ============================================================================
// Requirement 3: Varied / diverse rows for the paid teacher
// ============================================================================

#[test]
fn select_diversity_represents_distinct_clusters_before_repeating_near_duplicates() {
    let tmp = TempDir::new("select_diverse");
    let dir = tmp.path();
    write_basic_splits(dir);
    write_clustered_pool(dir);

    // 1. Default selection with `--max-queries 6`: all 5 distinct clusters + 1 rep from the
    //    20 near-duplicate cluster must be selected (never 6 copies of the same cluster!).
    let out = lemmata_mock(
        dir,
        &[
            "teacher",
            "select",
            "--unlabeled",
            "pool.jsonl",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "-c",
            "english",
            "--max-queries",
            "6",
            "--output",
            "runs/q6.jsonl",
        ],
    );
    assert_ok(&out);
    let q6 = ids(&read_jsonl(&dir.join("runs/q6.jsonl")));
    assert_eq!(q6.len(), 6, "expected 6 queued rows: {q6:?}");
    assert!(!q6.contains(&"leak_test".to_string()), "leaked test row!");
    let distinct_picked: Vec<_> = q6.iter().filter(|id| id.starts_with("dist_")).collect();
    let dup_picked: Vec<_> = q6.iter().filter(|id| id.starts_with("dup_")).collect();
    assert_eq!(
        distinct_picked.len(),
        5,
        "all 5 distinct clusters must be represented before repeating near-duplicates; got {q6:?}"
    );
    assert_eq!(
        dup_picked.len(),
        1,
        "only 1 representative from the 20 near-duplicate cluster should fill the remaining slot; got {q6:?}"
    );

    // 2. `--limit 6` alias works identically and is deterministic across runs.
    let out_limit = lemmata_mock(
        dir,
        &[
            "teacher",
            "select",
            "--unlabeled",
            "pool.jsonl",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "-c",
            "english",
            "--limit",
            "6",
            "--output",
            "runs/q6_alias.jsonl",
        ],
    );
    assert_ok(&out_limit);
    assert_eq!(
        ids(&read_jsonl(&dir.join("runs/q6_alias.jsonl"))),
        q6,
        "--limit must match --max-queries deterministically"
    );

    // 3. When budget exceeds the 6 distinct clusters (`--limit 8`), all 6 distinct clusters appear
    //    first, and only slots 7..8 backfill from the deferred near-duplicate cluster.
    let out8 = lemmata_mock(
        dir,
        &[
            "teacher",
            "select",
            "--unlabeled",
            "pool.jsonl",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "-c",
            "english",
            "--limit",
            "8",
            "--output",
            "runs/q8.jsonl",
        ],
    );
    assert_ok(&out8);
    let q8 = ids(&read_jsonl(&dir.join("runs/q8.jsonl")));
    assert_eq!(q8.len(), 8, "{q8:?}");
    assert_eq!(
        &q8[..6],
        &q6[..],
        "first 6 rows must represent all distinct clusters before repeating: {q8:?}"
    );
    assert!(
        q8[6..].iter().all(|id| id.starts_with("dup_")),
        "slots 7..8 should backfill from deferred cluster: {q8:?}"
    );

    // 4. `--no-diverse` opt-out reverts to pure uncertainty ranking (all 6 from `dup_*`).
    let out_raw = lemmata_mock(
        dir,
        &[
            "teacher",
            "select",
            "--unlabeled",
            "pool.jsonl",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "-c",
            "english",
            "--no-diverse",
            "--max-queries",
            "6",
            "--output",
            "runs/q6_raw.jsonl",
        ],
    );
    assert_ok(&out_raw);
    let q6_raw = ids(&read_jsonl(&dir.join("runs/q6_raw.jsonl")));
    assert_eq!(q6_raw.len(), 6);
    assert!(
        q6_raw.iter().all(|id| id.starts_with("dup_")),
        "--no-diverse should rank purely by uncertainty: {q6_raw:?}"
    );

    // 5. Invalid `--max-similarity` is rejected cleanly before writing output.
    let bad = lemmata_mock(
        dir,
        &[
            "teacher",
            "select",
            "--unlabeled",
            "pool.jsonl",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "--max-similarity",
            "1.5",
            "--output",
            "runs/bad.jsonl",
        ],
    );
    assert!(!bad.status.success());
    assert!(
        String::from_utf8_lossy(&bad.stderr).contains("--max-similarity"),
        "{}",
        String::from_utf8_lossy(&bad.stderr)
    );
    assert!(!dir.join("runs/bad.jsonl").exists());

    // 6. Atomic writes: no stray .tmp files in runs/.
    let stray: Vec<_> = std::fs::read_dir(dir.join("runs"))
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|ext| ext == "tmp"))
        .collect();
    assert!(stray.is_empty(), "stray tmp files: {stray:?}");
}

#[test]
fn select_diversity_respects_leakage_group_id_and_backfills_small_pools() {
    let tmp = TempDir::new("select_groups");
    let dir = tmp.path();
    write_basic_splits(dir);

    // 8 high-uncertainty rows with COMPLETELY distinct wording, all sharing leakage_group_id="grp_a",
    // plus 3 medium-uncertainty rows in distinct leakage groups ("grp_b", "grp_c", "grp_d").
    let group_a_texts = [
        "Morning checklist item pending review from regional operations desk",
        "Quarterly compliance questionnaire awaiting signoff by legal counsel",
        "Partner onboarding package needs manual verification before activation",
        "Unusual workspace permission drift reported across regional offices",
        "Customer requested custom retention schedule for archived audit logs",
        "Enterprise sandbox provisioning stalled waiting on domain approval",
        "Regional coordinator asked about transferring ownership of legacy seat",
        "Follow up inquiry regarding annual security review documentation",
    ];
    let mut pool = Vec::new();
    for (i, text) in group_a_texts.iter().enumerate() {
        pool.push(json!({
            "id": format!("ga_{i}"),
            "state": {"text": text},
            "metadata": {"leakage_group_id": "grp_a"},
            "source_uri": "test"
        }));
    }
    for (id, grp, text) in [
        (
            "gb_0",
            "grp_b",
            "My card was charged twice for the annual subscription renewal",
        ),
        (
            "gc_0",
            "grp_c",
            "The mobile app crashes immediately after scanning a QR code",
        ),
        (
            "gd_0",
            "grp_d",
            "Please send a corrected VAT invoice for our October statement",
        ),
    ] {
        pool.push(json!({
            "id": id,
            "state": {"text": text},
            "metadata": {"leakage_group_id": grp},
            "source_uri": "test"
        }));
    }
    write_jsonl(&dir.join("pool.jsonl"), &pool);

    // Budget = 4: must select 1 row from each of the 4 leakage groups before repeating grp_a!
    let out4 = lemmata_mock(
        dir,
        &[
            "teacher",
            "select",
            "--unlabeled",
            "pool.jsonl",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "-c",
            "english",
            "--max-queries",
            "4",
            "--output",
            "q4.jsonl",
        ],
    );
    assert_ok(&out4);
    let q4 = ids(&read_jsonl(&dir.join("q4.jsonl")));
    assert_eq!(q4.len(), 4, "{q4:?}");
    let q4_set: BTreeSet<&str> = q4.iter().map(String::as_str).collect();
    assert!(
        q4_set.contains("ga_0")
            && q4_set.contains("gb_0")
            && q4_set.contains("gc_0")
            && q4_set.contains("gd_0"),
        "expected all 4 leakage_group_ids represented (at most 1 per group): {q4:?}"
    );

    // Budget = 6 (larger than the 4 groups): first 4 cover all 4 groups, slots 5..6 backfill grp_a.
    let out6 = lemmata_mock(
        dir,
        &[
            "teacher",
            "select",
            "--unlabeled",
            "pool.jsonl",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "-c",
            "english",
            "--max-queries",
            "6",
            "--output",
            "q6.jsonl",
        ],
    );
    assert_ok(&out6);
    let q6 = ids(&read_jsonl(&dir.join("q6.jsonl")));
    assert_eq!(q6.len(), 6, "{q6:?}");
    assert_eq!(&q6[..4], &q4[..], "distinct groups must come first: {q6:?}");
    assert!(
        q6[4..].iter().all(|id| id.starts_with("ga_")),
        "remaining budget should backfill from grp_a: {q6:?}"
    );
}

// ============================================================================
// Requirement 1: Hyperparameter flags on `teacher round` + diversity in `teacher round`
// ============================================================================

/// Tiny Python script run as `uv`: verifies bundle manifest, builds a real 5-layer-verifiable
/// LoRA adapter artifact (including `trained_inputs.sha256.bin`, `adapter_model.safetensors`,
/// `adapter_config.json`, and `training_manifest.json`), and logs the hyperparameters it saw.
#[cfg(unix)]
fn install_mock_uv_trainer(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let bin = dir.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let py = bin.join("fake_train_worker.py");
    std::fs::write(
        &py,
        r#"import hashlib, json, os, struct, sys

# Locate --bundle-dir in argv
args = sys.argv[1:]
bundle_dir = None
for i, a in enumerate(args):
    if a == "--bundle-dir" and i + 1 < len(args):
        bundle_dir = args[i + 1]
        break
assert bundle_dir, f"missing --bundle-dir in {args}"
if not os.path.isabs(bundle_dir):
    started_in = os.environ.get("LEMMATA_STARTED_IN")
    if started_in:
        bundle_dir = os.path.join(started_in, bundle_dir)
run_dir = os.path.dirname(os.path.abspath(bundle_dir))
art_dir = os.path.join(run_dir, "artifacts")
os.makedirs(art_dir, exist_ok=True)

with open(os.path.join(bundle_dir, "bundle_manifest.json")) as f:
    bm = json.load(f)

# Record observed bundle hyperparameters for assertions.
log_path = os.environ.get("B2_TRAIN_LOG")
if log_path:
    with open(log_path, "a") as lf:
        lf.write(json.dumps({
            "hyperparameters": bm["hyperparameters"],
            "method": bm["method"],
            "train_rows": bm["splits"]["train"]["rows"],
            "has_test_file": os.path.exists(os.path.join(bundle_dir, "data", "test.jsonl")),
        }) + "\n")

def state_text(state):
    if isinstance(state, str):
        return state
    if isinstance(state, dict) and len(state) == 1 and isinstance(state.get("text"), str):
        return state["text"]
    return json.dumps(state, separators=(",", ":"), sort_keys=True)

def norm_text(s):
    return " ".join(s.replace("\x00", "").replace("\ufeff", "").lower().split())

def prefix64(b):
    return int.from_bytes(hashlib.sha256(b).digest()[:8], "little")

exact, norm = set(), set()
for split_name in ("train", "val", "cal"):
    p = os.path.join(bundle_dir, "data", f"{split_name}.jsonl")
    if not os.path.exists(p):
        continue
    with open(p) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            raw = state_text(item["state"])
            exact.add(prefix64(raw.encode("utf-8")))
            n = norm_text(raw)
            if n:
                norm.add(prefix64(n.encode("utf-8")))

exact_sorted = sorted(exact)
norm_sorted = sorted(norm)
flt_path = os.path.join(art_dir, "trained_inputs.sha256.bin")
with open(flt_path, "wb") as f:
    f.write(b"LMFT1\0\0\0")
    f.write(struct.pack("<QQ", len(exact_sorted), len(norm_sorted)))
    for v in exact_sorted:
        f.write(struct.pack("<Q", v))
    for v in norm_sorted:
        f.write(struct.pack("<Q", v))

# Minimal valid safetensors adapter
header_obj = {
    "layers.0.attn.Wqkv.lora_A.weight": {"dtype": "F32", "shape": [1, 2], "data_offsets": [0, 8]},
    "layers.0.attn.Wqkv.lora_B.weight": {"dtype": "F32", "shape": [2, 1], "data_offsets": [8, 16]},
}
header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
st_bytes = struct.pack("<Q", len(header_bytes)) + header_bytes + (b"\x00" * 16)
st_path = os.path.join(art_dir, "adapter_model.safetensors")
with open(st_path, "wb") as f:
    f.write(st_bytes)
st_sha = hashlib.sha256(st_bytes).hexdigest()

with open(os.path.join(art_dir, "adapter_config.json"), "w") as f:
    json.dump({
        "peft_type": "LORA",
        "r": bm["method"].get("r", 16),
        "lora_alpha": bm["method"].get("lora_alpha", 32.0),
        "use_rslora": bm["method"].get("use_rslora", True),
        "target_modules": bm["method"].get("target_modules", ["attn.Wqkv"]),
    }, f)

splits = bm["splits"]
manifest = {
    "manifest_version": bm["manifest_version"],
    "run_id": bm["run_id"],
    "status": "completed",
    "created_by_lemmata_version": bm["created_by_lemmata_version"],
    "base_model": bm["base_model"],
    "schema": bm["schema"],
    "dataset_provenance": {
        "split_id": bm.get("split_id"),
        "train": splits["train"],
        "val": splits.get("val"),
        "cal": splits.get("cal"),
        "locked_test_guard": {
            "expected_test_file_sha256": bm.get("expected_test_file_sha256"),
            "trained_inputs_filter_file": "trained_inputs.sha256.bin",
            "trained_unique_exact_hashes": len(exact_sorted),
            "trained_unique_norm_hashes": len(norm_sorted),
        },
    },
    "method": bm["method"],
    "hyperparameters": bm["hyperparameters"],
    "chunking": bm.get("chunking"),
    "preprocessor": bm.get("preprocessor"),
    "results": {
        "val_best_raw": {"accuracy": 0.9, "macro_f1": 0.9, "true_nll": 0.2, "ece": 0.05}
    },
    "environment": {"gpu_name": "mock-gpu", "wall_time_secs": 12.0},
    "artifacts": {
        "adapter_safetensors_sha256": st_sha,
        "adapter_bytes": len(st_bytes),
    },
}
with open(os.path.join(art_dir, "training_manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
"#,
    )
    .unwrap();
    let uv = bin.join("uv");
    std::fs::write(
        &uv,
        format!("#!/bin/sh\nexec python3 '{}' \"$@\"\n", py.display()),
    )
    .unwrap();
    std::fs::set_permissions(&uv, std::fs::Permissions::from_mode(0o755)).unwrap();
}

#[cfg(unix)]
fn install_mock_teacher(dir: &Path) {
    std::fs::write(
        dir.join("teacher.py"),
        r#"import json, sys
for line in sys.stdin:
    q = json.loads(line)
    with open("asked_teacher.txt", "a") as log:
        log.write(q["id"] + "\n")
    text = q["state"]["text"].lower()
    dept = "technical" if any(k in text for k in ("crash", "outage", "bug", "error")) else "billing"
    print(json.dumps({
        "id": q["id"],
        "ground_truth": {"dept": dept},
        "teacher_confidence": {"dept": 0.9},
        "cost_usd": 0.01,
    }), flush=True)
"#,
    )
    .unwrap();
}

#[cfg(unix)]
#[test]
fn teacher_round_hyperparams_bounds_passthrough_and_diverse_selection() {
    if !Command::new("python3")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        return;
    }
    let tmp = TempDir::new("round_hparams");
    let dir = tmp.path();
    write_basic_splits(dir);
    write_clustered_pool(dir);
    install_mock_uv_trainer(dir);
    install_mock_teacher(dir);

    // 1. Invalid bounds must fail fast BEFORE calling the teacher or training.
    for (flag, val) in [
        ("--epochs", "0"),
        ("--lora-rank", "0"),
        ("--lr", "0"),
        ("--lr", "-0.001"),
        ("--lr-head", "0"),
        ("--lr-head", "-0.001"),
        ("--max-similarity", "1.5"),
    ] {
        let out = lemmata_mock(
            dir,
            &[
                "teacher",
                "round",
                "--unlabeled",
                "pool.jsonl",
                "--split-dir",
                "splits",
                "--schema",
                "schema.json",
                "-c",
                "english",
                "--teacher-cmd",
                "python3 teacher.py",
                "--tier",
                "2",
                "--cpu",
                "--out",
                "fly_bad",
                &format!("{flag}={val}"),
            ],
        );
        assert!(
            !out.status.success(),
            "expected {flag}={val} to fail; stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !dir.join("asked_teacher.txt").exists(),
            "{flag}={val} must fail before calling teacher"
        );
    }

    // 2. Valid `--epochs 2 --lora-rank 8 --lr 0.00005 --lr-head 0.0002` with `--max-queries-per-round 6`:
    //    - Diversity-aware selection sends 1 dup rep + all 5 distinct rows to the paid teacher!
    //    - Tier 2 receives epochs=2, r=8, lr_lora=5e-5, lr_head=2e-4 in bundle_manifest.json!
    //    - round_1/round.json and runs/ledger.jsonl record those hyperparameters!
    let train_log = dir.join("train_log.jsonl");
    let path_env = std::env::var("PATH").unwrap_or_default();
    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .current_dir(dir)
        .env("PATH", format!("{}:{path_env}", dir.join("bin").display()))
        .env("LEMMATA_BACKEND", "mock")
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .env("LEMMATA_MODELS_DIR", dir.join("models"))
        .env("UV_OFFLINE", "1")
        .env("B2_TRAIN_LOG", &train_log)
        .args([
            "teacher",
            "round",
            "--unlabeled",
            "pool.jsonl",
            "--split-dir",
            "splits",
            "--schema",
            "schema.json",
            "-c",
            "english",
            "--teacher-cmd",
            "python3 teacher.py",
            "--tier",
            "2",
            "--cpu",
            "--rounds",
            "1",
            "--max-queries-per-round",
            "6",
            "--epochs",
            "2",
            "--lora-rank",
            "8",
            "--lr",
            "0.00005",
            "--lr-head",
            "0.0002",
            "--out",
            "flywheel",
        ])
        .output()
        .unwrap();
    assert_ok(&out);

    // Paid teacher received varied rows (1 near-dup rep + all 5 distinct clusters).
    let asked: Vec<String> = std::fs::read_to_string(dir.join("asked_teacher.txt"))
        .unwrap()
        .lines()
        .map(String::from)
        .collect();
    assert_eq!(asked.len(), 6, "{asked:?}");
    let distinct_asked = asked.iter().filter(|id| id.starts_with("dist_")).count();
    assert_eq!(
        distinct_asked, 5,
        "teacher round must send all 5 distinct clusters before repeating near-duplicates; got {asked:?}"
    );

    // Training bundle received exact hyperparameters and zero test leakage.
    let logged = read_jsonl(&train_log);
    assert_eq!(logged.len(), 1, "{logged:?}");
    assert_eq!(logged[0]["has_test_file"], false);
    assert_eq!(logged[0]["hyperparameters"]["epochs"], 2);
    assert_eq!(logged[0]["method"]["r"], 8);
    assert!(
        (logged[0]["hyperparameters"]["lr_lora"].as_f64().unwrap() - 5e-5).abs() < 1e-12,
        "{}",
        logged[0]
    );
    assert!(
        (logged[0]["hyperparameters"]["lr_head"].as_f64().unwrap() - 2e-4).abs() < 1e-12,
        "{}",
        logged[0]
    );

    // Round report JSON records the training hyperparameters cleanly.
    let r1 = read_json(&dir.join("flywheel/round_1/round.json"));
    assert_eq!(r1["complete"], true, "{r1}");
    assert_eq!(r1["epochs"], 2, "{r1}");
    assert_eq!(r1["lora_rank"], 8, "{r1}");
    assert!((r1["lr"].as_f64().unwrap() - 5e-5).abs() < 1e-12, "{r1}");
    assert!(
        (r1["lr_head"].as_f64().unwrap() - 2e-4).abs() < 1e-12,
        "{r1}"
    );
    assert_eq!(r1["tier2"]["promoted"], true, "{r1}");

    // Ledger record also records the configured hyperparameters.
    let ledger = read_jsonl(&dir.join("runs/ledger.jsonl"));
    let round_rec = ledger
        .iter()
        .find(|r| r["kind"] == "teacher_round")
        .expect("missing teacher_round ledger record");
    assert_eq!(round_rec["config"]["epochs"], 2, "{round_rec}");
    assert_eq!(round_rec["config"]["lora_rank"], 8, "{round_rec}");
    assert!(
        (round_rec["config"]["lr"].as_f64().unwrap() - 5e-5).abs() < 1e-12,
        "{round_rec}"
    );
    assert!(
        (round_rec["config"]["lr_head"].as_f64().unwrap() - 2e-4).abs() < 1e-12,
        "{round_rec}"
    );

    // Round 0 omits optional hyperparam keys (`skip_serializing_if = "Option::is_none"`).
    let r0 = read_json(&dir.join("flywheel/round_0/round.json"));
    for key in ["epochs", "lora_rank", "lr", "lr_head", "provider"] {
        assert!(
            r0.get(key).is_none(),
            "round 0 should omit unset optional key {key}: {r0}"
        );
    }
}

// ============================================================================
// Requirement 2: Training on AWS in `teacher round` (deterministic mock-`aws`)
// ============================================================================

#[cfg(unix)]
mod aws_round_tests {
    use super::*;
    use lemmata::engine::dataset::sha256_hex;
    use lemmata::engine::metrics::format_utc_secs;
    use std::os::unix::fs::PermissionsExt;

    const REGION: &str = "us-west-2";
    const GPU_IMAGE: &str = "Deep Learning Base OSS Nvidia Driver GPU AMI";

    /// Minimal fake `aws` CLI script backing S3 and EC2 in a local directory (zero network).
    const FAKE_AWS: &str = r#"#!/bin/sh
dir=$(cd "$(dirname "$0")/.." && pwd)
sep=$(printf '\037')
fail() { echo "$1" >&2; exit 254; }

answer() {
  for file in "$dir/answers/$1.$2" "$dir/answers/$1"; do
    if [ -e "$file.err" ]; then cat "$file.err" >&2; exit 254; fi
    if [ -e "$file.out" ]; then cat "$file.out"; return 0; fi
  done
  return 1
}

fake_s3() {
  verb=$1 from=$2 to=$3
  object=$dir/${from#s3://}
  case "$verb $from $to" in
    "cp "*" s3://"*)
      target=$dir/${to#s3://}
      mkdir -p "$(dirname "$target")"
      if [ "$from" = - ]; then cat > "$target.new.$$"; else cp "$from" "$target.new.$$"; fi
      mv "$target.new.$$" "$target" ;;
    "cp s3://"*)
      [ -f "$object" ] || fail 'fatal error: An error occurred (404) when calling the HeadObject operation: Not Found'
      if [ "$to" = - ]; then cat "$object"; else cp "$object" "$to"; fi ;;
    "rm s3://"*) rm -rf "$object" ;;
  esac
}

fake_ec2() {
  case "$1" in
    run-instances)
      cat > "$dir/user-data.$2"
      answer "ec2.$1" "$2" && return
      id=i-$(printf '%017x' "$2")
      line=$(tail -n 1 "$dir/mine.$$")
      tags=$(echo "$line" | sed 's/.*"ResourceType":"instance","Tags":\(\[[^]]*\]\).*/\1/')
      token=$(echo "$line" | sed "s/.*--client-token$sep\([^$sep]*\).*/\1/")
      case "$line" in *'"MarketType":"spot"'*) life='"InstanceLifecycle":"spot",' ;; *) life= ;; esac
      case "$line" in *--iam-instance-profile*) role='"IamInstanceProfile":{"Arn":"arn"},' ;; *) role= ;; esac
      mkdir -p "$dir/instances"
      echo "{\"InstanceId\":\"$id\",\"InstanceType\":\"g6.xlarge\",$life$role\"ClientToken\":\"$token\",\"State\":{\"Name\":\"running\"},\"LaunchTime\":\"$(date -u +%Y-%m-%dT%H:%M:%S+00:00)\",\"Tags\":$tags}" > "$dir/instances/$id"
      echo "{\"Instances\":[$(cat "$dir/instances/$id")]}" ;;
    describe-instances)
      answer "ec2.$1" "$2" && return
      line=$(cat "$dir/mine.$$") all=
      for file in "$dir"/instances/*; do
        [ -e "$file" ] || continue
        id=${file##*/}
        case "$line" in
          *'"instance-id"'*) case "$line" in *"\"$id\""*) ;; *) continue ;; esac ;;
          *'"client-token"'*) grep -q "$(sed 's/.*"client-token","Values":\["\([^"]*\)".*/\1/' "$dir/mine.$$")" "$file" || continue ;;
          *) grep -q '"Key":"ManagedBy","Value":"lemmata"' "$file" || continue ;;
        esac
        all="$all${all:+,}$(cat "$file")"
      done
      echo "{\"Reservations\":[{\"Instances\":[$all]}]}" ;;
    terminate-instances)
      answer "ec2.$1" "$2" && return
      for id in "$dir"/instances/*; do
        if grep -q "$sep${id##*/}$sep" "$dir/mine.$$"; then
          sed 's/"State":{"Name":"[a-z-]*"}/"State":{"Name":"shutting-down"}/' "$id" > "$dir/changed.$$"
          mv "$dir/changed.$$" "$id"
        fi
      done
      echo '{}' ;;
    *) answer "ec2.$1" "$2" || echo '{}' ;;
  esac
}

printf "%s$sep" "$@" > "$dir/mine.$$"
echo >> "$dir/mine.$$"
cat "$dir/mine.$$" >> "$dir/calls"
n=$(grep -c "^$1$sep$2$sep" "$dir/calls")
trap 'rm -f "$dir/mine.$$"' EXIT
case "$1 $2" in
  "s3 cp" | "s3 rm") shift; fake_s3 "$@" ;;
  "s3api head-object")
    [ -f "$dir/$4/$6" ] || fail 'An error occurred (404) when calling the HeadObject operation: Not Found'
    echo '{}' ;;
  "s3api get-object")
    shift 2
    bucket= key= range= outfile=
    while [ $# -gt 0 ]; do
      case "$1" in
        --bucket) bucket=$2; shift 2 ;;
        --key) key=$2; shift 2 ;;
        --range) range=$2; shift 2 ;;
        --output|--region|--profile|--cli-connect-timeout|--cli-read-timeout) shift 2 ;;
        -*) shift ;;
        *) outfile=$1; shift ;;
      esac
    done
    object="$dir/$bucket/$key"
    [ -f "$object" ] || fail 'An error occurred (NoSuchKey) when calling the GetObject operation: The specified key does not exist.'
    size=$(wc -c < "$object" | tr -d ' ')
    if [ -n "$range" ]; then
      start=${range#bytes=}
      start=${start%-*}
      if [ "$size" -eq 0 ] || [ "$start" -ge "$size" ]; then
        fail 'An error occurred (InvalidRange) when calling the GetObject operation: The requested range is not satisfiable'
      fi
      tail -c "+$((start + 1))" "$object" > "$outfile"
      end=$((size - 1))
      len=$((size - start))
      echo "{\"AcceptRanges\":\"bytes\",\"ContentLength\":$len,\"ContentRange\":\"bytes $start-$end/$size\"}"
    else
      cp "$object" "$outfile"
      echo "{\"AcceptRanges\":\"bytes\",\"ContentLength\":$size}"
    fi ;;
  ec2\ *) fake_ec2 "$2" "$n" ;;
  *) answer "$1.$2" "$n" || echo '{}' ;;
esac
"#;

    fn aws_id(kind: &str, n: u64) -> String {
        format!("{kind}-{n:017x}")
    }

    fn now_secs() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
    }

    struct FakeAwsEnv {
        tmp: TempDir,
    }

    impl FakeAwsEnv {
        fn new(tag: &str, no_role: bool) -> Self {
            let env = Self {
                tmp: TempDir::new(tag),
            };
            let dir = env.path();
            for sub in ["bin", "answers", "my-bucket", "instances", "config/lemmata"] {
                std::fs::create_dir_all(dir.join(sub)).unwrap();
            }
            let aws_bin = dir.join("bin/aws");
            std::fs::write(&aws_bin, FAKE_AWS).unwrap();
            std::fs::set_permissions(&aws_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

            env.answer(
                "sts.get-caller-identity",
                &json!({"Account": "0".repeat(12), "Arn": "arn"}),
            );
            env.answer(
                "ec2.describe-security-groups",
                &json!({"SecurityGroups": [{"GroupId": aws_id("sg", 1), "VpcId": aws_id("vpc", 1)}]}),
            );
            let subnet = |n: u64, zone: &str| {
                json!({
                    "SubnetId": aws_id("subnet", n),
                    "VpcId": aws_id("vpc", 1),
                    "AvailabilityZone": zone,
                    "MapPublicIpOnLaunch": true
                })
            };
            env.answer(
                "ec2.describe-subnets",
                &json!({"Subnets": [subnet(1, "us-west-2a"), subnet(2, "us-west-2b")]}),
            );
            env.answer(
                "ec2.describe-route-tables",
                &json!({"RouteTables": [{
                    "Associations": [{"Main": true}],
                    "Routes": [{"DestinationCidrBlock": "0.0.0.0/0", "GatewayId": aws_id("igw", 1), "State": "active"}],
                }]}),
            );
            env.answer(
                "ec2.describe-spot-price-history",
                &json!({"SpotPriceHistory": [
                    {"AvailabilityZone": "us-west-2a", "SpotPrice": "0.72"},
                    {"AvailabilityZone": "us-west-2b", "SpotPrice": "0.42"},
                ]}),
            );
            env.answer(
                "ec2.describe-images",
                &json!({"Images": [{
                    "ImageId": aws_id("ami", 2),
                    "Name": format!("{GPU_IMAGE} (Ubuntu 24.04) 20261201"),
                    "CreationDate": "2026-12-01T00:00:00.000Z",
                    "RootDeviceName": "/dev/sda1",
                    "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 75}}],
                }]}),
            );
            let profile_line = if no_role {
                env.answer(
                    "configure.export-credentials",
                    &json!({
                        "Version": 1,
                        "AccessKeyId": "my-key-id",
                        "SecretAccessKey": "do_not_show_key",
                        "SessionToken": "my-session",
                        "Expiration": format_utc_secs(now_secs() + 3600),
                    }),
                );
                ""
            } else {
                "my-worker"
            };
            let toml = format!(
                "[aws]\ns3_bucket = \"my-bucket\"\ns3_prefix = \"runs\"\ninstance_profile = \"{profile_line}\"\nsecurity_group_id = \"{}\"\n",
                aws_id("sg", 1)
            );
            std::fs::write(dir.join("config/lemmata/providers.toml"), toml).unwrap();

            write_basic_splits(dir);
            write_clustered_pool(dir);
            install_mock_teacher(dir);
            env
        }

        fn path(&self) -> &Path {
            self.tmp.path()
        }

        fn answer(&self, op: &str, v: &Value) {
            std::fs::write(self.path().join(format!("answers/{op}.out")), v.to_string()).unwrap();
        }

        fn lemmata(&self, args: &[&str]) -> Command {
            let dir = self.path();
            let path = std::env::var("PATH").unwrap_or_default();
            let mut cmd = Command::new(env!("CARGO_BIN_EXE_lemmata"));
            cmd.current_dir(dir)
                .env_clear()
                .envs(std::env::var_os("LD_LIBRARY_PATH").map(|v| ("LD_LIBRARY_PATH", v)))
                .env("PATH", format!("{}:{path}", dir.join("bin").display()))
                .env("HOME", dir)
                .env("XDG_CONFIG_HOME", dir.join("config"))
                .env("LEMMATA_BACKEND", "mock")
                .env("LEMMATA_CACHE_DIR", dir.join("cache"))
                .env("LEMMATA_MODELS_DIR", dir.join("models"))
                .env("UV_OFFLINE", "1")
                .env("AWS_REGION", REGION)
                .args(args);
            cmd
        }

        fn calls(&self, service: &str, op: &str) -> Vec<Vec<String>> {
            let all = std::fs::read_to_string(self.path().join("calls")).unwrap_or_default();
            all.lines()
                .map(|l| {
                    l.trim_end_matches('\u{1f}')
                        .split('\u{1f}')
                        .map(String::from)
                        .collect::<Vec<_>>()
                })
                .filter(|c| c.len() >= 2 && c[0] == service && c[1] == op)
                .collect()
        }
    }

    /// Wait for an uploaded job bundle in fake S3, unpack it, generate a genuine 5-layer-verifiable
    /// LoRA adapter artifact (optionally tampered to verify 5-layer tamper rejection, or with a
    /// high calibration temperature to verify gold-val gate rejection), tar it to
    /// `artifacts.tar.00`, and write `live/status.json` as completed.
    fn simulate_remote_worker(
        dir: &Path,
        tamper_weights: bool,
        cal_temperature: Option<f64>,
        done: &AtomicBool,
    ) -> Option<Value> {
        let jobs_root = dir.join("my-bucket/runs/jobs");
        let job_dir = (0..300).find_map(|_| {
            if let Ok(entries) = std::fs::read_dir(&jobs_root) {
                for e in entries.flatten() {
                    let p = e.path();
                    if p.join("bundle.tar.gz").exists() {
                        return Some(p);
                    }
                }
            }
            if done.load(Ordering::Relaxed) {
                return None;
            }
            std::thread::sleep(Duration::from_millis(50));
            None
        })?;

        let work = dir.join("sim_worker");
        std::fs::create_dir_all(&work).unwrap();
        let status = Command::new("tar")
            .args([
                "-xzf",
                job_dir.join("bundle.tar.gz").to_str().unwrap(),
                "-C",
                work.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(status.success(), "tar -xzf bundle.tar.gz failed");

        let bundle_dir = work.join("bundle");
        assert!(
            !bundle_dir.join("data/test.jsonl").exists(),
            "test.jsonl must NEVER be included in remote AWS bundle!"
        );
        let bm = read_json(&bundle_dir.join("bundle_manifest.json"));

        // Build real 5-layer-verifiable artifacts in work/artifacts/.
        let art_dir = work.join("artifacts");
        std::fs::create_dir_all(&art_dir).unwrap();

        // Build TrainedInputsFilter over bundle's train/val/cal rows.
        let mut all_items = Vec::new();
        for split in ["train", "val", "cal"] {
            let p = bundle_dir.join(format!("data/{split}.jsonl"));
            if p.exists() {
                for row in read_jsonl(&p) {
                    all_items.push(lemmata::datasource::DataItem::new(
                        row["id"].as_str().unwrap(),
                        row["state"].clone(),
                        "bundle",
                    ));
                }
            }
        }
        let filter = lemmata::engine::TrainedInputsFilter::from_items(&all_items);
        std::fs::write(art_dir.join("trained_inputs.sha256.bin"), filter.to_bytes()).unwrap();

        let header = json!({
            "layers.0.attn.Wqkv.lora_A.weight": {"dtype": "F32", "shape": [1, 2], "data_offsets": [0, 8]},
            "layers.0.attn.Wqkv.lora_B.weight": {"dtype": "F32", "shape": [2, 1], "data_offsets": [8, 16]},
        })
        .to_string();
        let mut st_bytes = (header.len() as u64).to_le_bytes().to_vec();
        st_bytes.extend_from_slice(header.as_bytes());
        st_bytes.extend_from_slice(&[0u8; 16]);
        let st_sha = sha256_hex(&st_bytes);
        if tamper_weights {
            // Flip one byte after recording SHA so Layer 1 verification catches tampering.
            let last = st_bytes.len() - 1;
            st_bytes[last] ^= 0xff;
        }
        std::fs::write(art_dir.join("adapter_model.safetensors"), &st_bytes).unwrap();
        std::fs::write(
            art_dir.join("adapter_config.json"),
            json!({
                "peft_type": "LORA",
                "r": bm["method"]["r"],
                "lora_alpha": bm["method"]["lora_alpha"],
                "use_rslora": bm["method"]["use_rslora"],
                "target_modules": bm["method"]["target_modules"],
            })
            .to_string(),
        )
        .unwrap();

        let mut tar_members = vec![
            "adapter_model.safetensors",
            "adapter_config.json",
            "trained_inputs.sha256.bin",
            "training_manifest.json",
        ];
        let cal_sha = cal_temperature.map(|temp| {
            let cal_json = json!({
                "checkpoint": "convaiinnovations/laya",
                "temperature": temp,
                "temperature_by_options": {"choice_2": temp},
                "loss_function": "nll",
                "metadata": {
                    "dataset": "cal",
                    "samples_evaluated": 2,
                    "raw_mean_ece": 0.1,
                    "calibrated_mean_ece": 0.4,
                    "improvement_pct": -300.0,
                    "calibrated_at": "2026-01-01T00:00:00Z"
                }
            })
            .to_string();
            let cal_path = art_dir.join("lemmata_calibration.json");
            std::fs::write(&cal_path, &cal_json).unwrap();
            tar_members.push("lemmata_calibration.json");
            sha256_hex(cal_json.as_bytes())
        });

        let splits = &bm["splits"];
        let mut artifacts_obj = json!({
            "adapter_safetensors_sha256": st_sha,
            "adapter_bytes": st_bytes.len(),
        });
        if let Some(csha) = cal_sha {
            artifacts_obj["calibration_sha256"] = json!(csha);
        }
        let manifest = json!({
            "manifest_version": bm["manifest_version"],
            "run_id": bm["run_id"],
            "status": "completed",
            "created_by_lemmata_version": bm["created_by_lemmata_version"],
            "base_model": bm["base_model"],
            "schema": bm["schema"],
            "dataset_provenance": {
                "split_id": bm.get("split_id"),
                "train": splits["train"],
                "val": splits.get("val"),
                "cal": splits.get("cal"),
                "locked_test_guard": {
                    "expected_test_file_sha256": bm.get("expected_test_file_sha256"),
                    "trained_inputs_filter_file": "trained_inputs.sha256.bin",
                    "trained_unique_exact_hashes": filter.exact_prefixes.len(),
                    "trained_unique_norm_hashes": filter.normalized_prefixes.len(),
                },
            },
            "method": bm["method"],
            "hyperparameters": bm["hyperparameters"],
            "chunking": bm.get("chunking"),
            "preprocessor": bm.get("preprocessor"),
            "results": {
                "val_best_raw": {"accuracy": 0.9, "macro_f1": 0.9, "true_nll": 0.2, "ece": 0.05}
            },
            "environment": {"gpu_name": "NVIDIA L4", "wall_time_secs": 20.0},
            "artifacts": artifacts_obj,
        });
        std::fs::write(
            art_dir.join("training_manifest.json"),
            serde_json::to_string_pretty(&manifest).unwrap(),
        )
        .unwrap();

        // Pack artifacts into `artifacts.tar.00` (uncompressed tar, matching worker.sh).
        let tar_path = job_dir.join("artifacts.tar.00");
        let mut tar_cmd = Command::new("tar");
        tar_cmd
            .args([
                "-C",
                art_dir.to_str().unwrap(),
                "-cf",
                tar_path.to_str().unwrap(),
            ])
            .args(&tar_members);
        let pack = tar_cmd.status().unwrap();
        assert!(pack.success(), "tar -cf artifacts.tar.00 failed");
        let tar_sha = sha256_hex(&std::fs::read(&tar_path).unwrap());

        let live = job_dir.join("live");
        std::fs::create_dir_all(&live).unwrap();
        std::fs::write(
            live.join("events.jsonl"),
            "{\"event\":\"step\",\"step\":1}\n",
        )
        .unwrap();
        let status_json = json!({
            "state": "completed",
            "exit_code": 0,
            "reason": "",
            "updated_at": now_secs(),
            "artifact_parts": 1,
            "artifact_sha256": tar_sha,
        });
        std::fs::write(live.join("status.json"), status_json.to_string()).unwrap();
        Some(bm)
    }

    #[test]
    fn teacher_round_aws_refuses_detach_and_cpu_before_work() {
        let env = FakeAwsEnv::new("aws_refuse", false);
        for (extra, reason_word) in [
            (vec!["--detach"], "gate"),
            (vec!["--cpu"], "GPU"),
            (vec!["--send-hf-token"], "HF_TOKEN"),
        ] {
            let mut args = vec![
                "teacher",
                "round",
                "--unlabeled",
                "pool.jsonl",
                "--split-dir",
                "splits",
                "--schema",
                "schema.json",
                "-c",
                "english",
                "--teacher-cmd",
                "python3 teacher.py",
                "--tier",
                "2",
                "--provider",
                "aws",
                "--max-hours",
                "0.05",
                "--budget-usd",
                "5",
                "--out",
                "flywheel",
            ];
            args.extend(extra.iter().copied());
            let out = env.lemmata(&args).output().unwrap();
            let err = String::from_utf8_lossy(&out.stderr);
            assert!(
                !out.status.success(),
                "expected {:?} to be refused; stdout={}",
                extra,
                String::from_utf8_lossy(&out.stdout)
            );
            assert!(
                err.contains(extra[0]) && err.contains(reason_word),
                "error should mention {} and '{}': {err}",
                extra[0],
                reason_word
            );
            assert!(
                !env.path().join("asked_teacher.txt").exists(),
                "must fail before calling teacher"
            );
            assert!(
                env.calls("ec2", "run-instances").is_empty(),
                "must fail before launching EC2"
            );
        }
    }

    #[test]
    fn teacher_round_aws_launches_verifies_evaluates_and_gates_promotion() {
        if !Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return;
        }
        // Run with `--no-role` (presigned links mode) to verify presigned links, hyperparams,
        // budget enforcement, 5-layer verification, gold val evaluation, and promotion gating.
        let env = FakeAwsEnv::new("aws_e2e_norole", true);
        let dir = env.path().to_path_buf();

        let done = AtomicBool::new(false);
        let (out, bundle_manifest) = std::thread::scope(|s| {
            let worker = s.spawn(|| simulate_remote_worker(&dir, false, None, &done));
            let out = env
                .lemmata(&[
                    "teacher",
                    "round",
                    "--unlabeled",
                    "pool.jsonl",
                    "--split-dir",
                    "splits",
                    "--schema",
                    "schema.json",
                    "-c",
                    "english",
                    "--teacher-cmd",
                    "python3 teacher.py",
                    "--tier",
                    "2",
                    "--rounds",
                    "1",
                    "--max-queries-per-round",
                    "6",
                    "--epochs",
                    "2",
                    "--lora-rank",
                    "8",
                    "--lr",
                    "0.00005",
                    "--provider",
                    "aws",
                    "--instance-type",
                    "g6.xlarge",
                    "--max-hours",
                    "0.05",
                    "--budget-usd",
                    "5",
                    "--progress",
                    "none",
                    "--out",
                    "flywheel",
                ])
                .output()
                .unwrap();
            done.store(true, Ordering::Relaxed);
            let bm = worker.join().unwrap();
            (out, bm)
        });
        assert_ok(&out);
        let bundle_manifest = bundle_manifest.expect("remote worker never saw bundle.tar.gz");

        // 1. EC2 launch happened cleanly with bounded TTL, requested instance type, and no secret leak.
        let launches = env.calls("ec2", "run-instances");
        assert_eq!(launches.len(), 1, "expected 1 EC2 launch: {launches:?}");
        let ud = std::fs::read_to_string(env.path().join("user-data.1")).unwrap();
        assert!(ud.contains("shutdown -h +3"), "{ud}");
        assert!(
            !ud.contains("do_not_show_key"),
            "presigned links must never leak SecretAccessKey"
        );

        // 2. Bundle sent to AWS received exact hyperparameters.
        assert_eq!(bundle_manifest["hyperparameters"]["epochs"], 2);
        assert_eq!(bundle_manifest["method"]["r"], 8);
        assert!(
            (bundle_manifest["hyperparameters"]["lr_lora"]
                .as_f64()
                .unwrap()
                - 5e-5)
                .abs()
                < 1e-12
        );

        // 3. 5-layer verification passed and round_1/round.json records AWS training & promotion gate.
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains("Verification Layer")
                && stdout.contains("5. Row-Level State Filter")
                && stdout.contains("0 leaked item(s)"),
            "expected 5-layer verification table in output:\n{stdout}"
        );
        let r1 = read_json(&env.path().join("flywheel/round_1/round.json"));
        assert_eq!(r1["complete"], true, "{r1}");
        assert_eq!(r1["provider"], "aws", "{r1}");
        assert_eq!(r1["epochs"], 2, "{r1}");
        assert_eq!(r1["lora_rank"], 8, "{r1}");
        assert_eq!(r1["tier2"]["promoted"], true, "{r1}");
        assert!(
            r1["tier2"]["candidate"]["accuracy"].is_number(),
            "expected gold val evaluation metrics: {r1}"
        );
        assert!(
            r1["system"]["model"]
                .as_str()
                .unwrap()
                .contains("round_1/tier2/artifacts"),
            "promoted champion should point to verified AWS artifacts: {r1}"
        );
        assert!(
            env.path()
                .join("flywheel/round_1/tier2/artifacts/training_manifest.json")
                .exists()
        );
    }

    #[test]
    fn teacher_round_aws_enforces_budget_cap() {
        if !Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return;
        }
        let env = FakeAwsEnv::new("aws_budget_cap", false);
        // Tiny budget ($0.01) cannot cover even 3 min of g6.xlarge -> must refuse before EC2 launch!
        let out = env
            .lemmata(&[
                "teacher",
                "round",
                "--unlabeled",
                "pool.jsonl",
                "--split-dir",
                "splits",
                "--schema",
                "schema.json",
                "-c",
                "english",
                "--teacher-cmd",
                "python3 teacher.py",
                "--tier",
                "2",
                "--rounds",
                "1",
                "--max-queries-per-round",
                "4",
                "--provider",
                "aws",
                "--max-hours",
                "0.05",
                "--budget-usd",
                "0.01",
                "--progress",
                "none",
                "--out",
                "flywheel",
            ])
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success(),
            "tiny budget must refuse launch:\n{}\n{err}",
            String::from_utf8_lossy(&out.stdout),
        );
        assert!(
            err.to_lowercase().contains("budget") || err.to_lowercase().contains("cost"),
            "expected budget refusal error, got:\n{err}"
        );
        assert!(
            !env.path().join("asked_teacher.txt").exists(),
            "tiny AWS budget must fail BEFORE calling the paid teacher"
        );
        assert!(
            env.calls("ec2", "run-instances").is_empty(),
            "over-budget run must never launch an EC2 instance"
        );
    }

    #[test]
    fn teacher_round_aws_deducts_budget_across_rounds_before_labelling_round_2() {
        if !Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return;
        }
        let env = FakeAwsEnv::new("aws_budget_multiround", false);
        let dir = env.path().to_path_buf();
        let done = AtomicBool::new(false);
        // Worst case for 0.05 h on g6.xlarge is ~$0.0686; Round 1 bills ~$0.0073.
        // A $0.072 budget covers Round 1, leaving ~$0.0647 (< $0.0686), so Round 2 must stop
        // cleanly BEFORE calling the paid teacher or launching a second EC2 instance!
        let out = std::thread::scope(|s| {
            let worker = s.spawn(|| simulate_remote_worker(&dir, false, None, &done));
            let out = env
                .lemmata(&[
                    "teacher",
                    "round",
                    "--unlabeled",
                    "pool.jsonl",
                    "--split-dir",
                    "splits",
                    "--schema",
                    "schema.json",
                    "-c",
                    "english",
                    "--teacher-cmd",
                    "python3 teacher.py",
                    "--tier",
                    "2",
                    "--rounds",
                    "2",
                    "--max-queries-per-round",
                    "4",
                    "--provider",
                    "aws",
                    "--max-hours",
                    "0.05",
                    "--budget-usd",
                    "0.072",
                    "--progress",
                    "none",
                    "--out",
                    "flywheel",
                ])
                .output()
                .unwrap();
            done.store(true, Ordering::Relaxed);
            let _ = worker.join().unwrap();
            out
        });
        assert_ok(&out);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("AWS training budget is spent"),
            "expected clean cross-round AWS budget stop message on stderr:\n{stderr}"
        );
        assert_eq!(
            env.calls("ec2", "run-instances").len(),
            1,
            "Round 2 must not launch a second EC2 instance"
        );
        let asked: Vec<String> = std::fs::read_to_string(env.path().join("asked_teacher.txt"))
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        assert_eq!(
            asked.len(),
            4,
            "Round 2 must stop before calling the paid teacher: {asked:?}"
        );
        assert!(env.path().join("flywheel/round_1/round.json").exists());
        assert!(!env.path().join("flywheel/round_2/round.json").exists());
    }

    #[test]
    fn teacher_round_aws_rejects_tampered_artifact_before_promotion() {
        if !Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return;
        }
        let env = FakeAwsEnv::new("aws_tamper", false);
        let dir = env.path().to_path_buf();
        let done = AtomicBool::new(false);
        let out = std::thread::scope(|s| {
            let worker = s.spawn(|| simulate_remote_worker(&dir, true, None, &done));
            let out = env
                .lemmata(&[
                    "teacher",
                    "round",
                    "--unlabeled",
                    "pool.jsonl",
                    "--split-dir",
                    "splits",
                    "--schema",
                    "schema.json",
                    "-c",
                    "english",
                    "--teacher-cmd",
                    "python3 teacher.py",
                    "--tier",
                    "2",
                    "--rounds",
                    "1",
                    "--max-queries-per-round",
                    "4",
                    "--provider",
                    "aws",
                    "--max-hours",
                    "0.05",
                    "--budget-usd",
                    "5",
                    "--progress",
                    "none",
                    "--out",
                    "flywheel",
                ])
                .output()
                .unwrap();
            done.store(true, Ordering::Relaxed);
            let _ = worker.join().unwrap();
            out
        });
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success(),
            "tampered artifact must fail 5-layer verification"
        );
        assert!(
            err.contains("Tamper") || err.contains("verification failed"),
            "expected tamper verification error, got:\n{err}"
        );
        let r1 = read_json(&env.path().join("flywheel/round_1/round.json"));
        assert_eq!(
            r1["complete"], false,
            "tampered round must not be marked complete or promoted: {r1}"
        );
        assert!(
            r1["tier2"].is_null(),
            "tampered tier2 must not promote: {r1}"
        );
    }

    #[test]
    fn teacher_round_aws_gate_keeps_champion_when_val_regresses() {
        if !Command::new("python3")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
        {
            return;
        }
        let env = FakeAwsEnv::new("aws_gate_reject", false);
        let dir = env.path().to_path_buf();
        let done = AtomicBool::new(false);
        let out = std::thread::scope(|s| {
            // High calibration temperature (15.0) inflates val NLL above round 0's champion!
            let worker = s.spawn(|| simulate_remote_worker(&dir, false, Some(15.0), &done));
            let out = env
                .lemmata(&[
                    "teacher",
                    "round",
                    "--unlabeled",
                    "pool.jsonl",
                    "--split-dir",
                    "splits",
                    "--schema",
                    "schema.json",
                    "-c",
                    "english",
                    "--teacher-cmd",
                    "python3 teacher.py",
                    "--tier",
                    "2",
                    "--rounds",
                    "1",
                    "--max-queries-per-round",
                    "4",
                    "--provider",
                    "aws",
                    "--max-hours",
                    "0.05",
                    "--budget-usd",
                    "5",
                    "--progress",
                    "none",
                    "--out",
                    "flywheel",
                ])
                .output()
                .unwrap();
            done.store(true, Ordering::Relaxed);
            let _ = worker.join().unwrap();
            out
        });
        assert_ok(&out);
        let r0 = read_json(&env.path().join("flywheel/round_0/round.json"));
        let r1 = read_json(&env.path().join("flywheel/round_1/round.json"));
        assert_eq!(r1["complete"], true, "{r1}");
        assert_eq!(r1["provider"], "aws", "{r1}");
        assert_eq!(
            r1["tier2"]["promoted"], false,
            "regressed AWS candidate must not be promoted: {r1}"
        );
        assert!(
            r1["tier2"]["candidate"]["nll"].as_f64().unwrap() > r0["val"]["nll"].as_f64().unwrap(),
            "expected candidate NLL regression: r0={r0} r1={r1}"
        );
        assert_eq!(
            r1["system"]["model"], "english",
            "champion must remain base model when AWS candidate is rejected: {r1}"
        );
    }
}
