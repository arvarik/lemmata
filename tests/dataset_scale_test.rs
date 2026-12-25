//! Regression & scale tests for L1:
//! - Benchmark split byte-identity lock
//! - Hugging Face official split separation
//! - Atomic file writes (temp file + rename)
//! - Mixed `;` / `,` CSV delimiter detection
//! - Negative / out-of-bounds span offset warnings on `dataset import`
//! - Fast span offset adjustment for >1,000 turns
//! - Streaming `.gz` / `.zst` decompression-bomb protection

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use lemmata::datasource::{DataItem, EvidenceUnit};
use lemmata::engine::doctor::{self, DoctorOptions};
use lemmata::engine::{
    DatasetImporter, DatasetSplitter, DeterministicRng, ImportConfig, ImportSource, SplitConfig,
    SplitRatios, file_sha256_hex, write_dataset_jsonl,
};
use lemmata::model::Question;
use serde_json::{Value, json};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("lemmata_l1_{tag}_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn write(&self, rel: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
        let p = self.0.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, bytes).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn three_question_schema() -> BTreeMap<String, Question> {
    serde_json::from_value(json!({
        "department": {
            "type": "choice",
            "instructions": "Which team should answer this support ticket?",
            "criteria": {
                "billing": "charges, refunds, invoices, tax, and declined cards",
                "technical": "errors, crashes, and features that do not work, on any page",
                "account": "sign-in, access rights, profiles, and personal data",
                "sales": "plans, quotes, trials, discounts, and more seats"
            }
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent is this ticket?",
            "criteria": [
                "no deadline",
                "slows work or has a deadline this week",
                "work is stopped now"
            ]
        },
        "needs_human": {
            "type": "noul",
            "instructions": "Does the customer ask to deal with a person?"
        }
    }))
    .unwrap()
}

/// Generates a deterministic 315-row grouped, multi-question dataset with template and near
/// duplicates, mirroring the structure of the benchmark split (`0.52,0.13,0.15,0.20`, seed 7,
/// `--group-col case_id`).
fn benchmark_like_dataset() -> Vec<DataItem> {
    let mut rng = DeterministicRng::new(77);
    let depts = ["billing", "technical", "account", "sales"];
    let vocab = [
        "invoice", "webhook", "checkout", "session", "account", "refund", "upgrade", "timeout",
        "cluster", "billing", "license", "seat", "token", "profile", "gateway", "metric", "alert",
        "receipt", "renewal", "sandbox", "latency", "quota", "webhook", "ledger",
    ];
    let mut items = Vec::with_capacity(315);
    for i in 0..315usize {
        // Groups of 1..=4 items sharing `case_id`, plus template & near-dup pairs.
        let case_id = format!("case_{:03}", i / 3);
        let dept = depts[i % 4];
        let urg = (i / 4) % 3;
        let human = (i % 5) < 2;
        let text = if i % 15 == 1 && i > 0 {
            // Template variant differing only in email + invoice number from i-1
            format!(
                "Customer user{i}@corp.example reports issue on invoice #INV-{} for ${}.00 in {dept} queue",
                1000 + i,
                50 + i
            )
        } else if i % 15 == 0 {
            format!(
                "Customer user{i}@corp.example reports issue on invoice #INV-{} for ${}.00 in {dept} queue",
                1000 + i,
                50 + i
            )
        } else if i % 19 == 2 && i >= 2 {
            // Near-duplicate of i-1 (only trailing word differs)
            let base: Vec<&str> = (0..18)
                .map(|k| vocab[(i - 1 + k * 7) % vocab.len()])
                .collect();
            format!(
                "Production support report regarding {} immediately",
                base.join(" ")
            )
        } else if i % 19 == 1 {
            let base: Vec<&str> = (0..18).map(|k| vocab[(i + k * 7) % vocab.len()]).collect();
            format!(
                "Production support report regarding {} today",
                base.join(" ")
            )
        } else {
            let words: Vec<String> = (0..14)
                .map(|_| {
                    format!(
                        "{}_{}",
                        vocab[rng.gen_range(vocab.len())],
                        rng.gen_range(999)
                    )
                })
                .collect();
            format!("Ticket {i} ({dept}): {}", words.join(" "))
        };
        let mut item = DataItem::new(format!("T{i:04}"), json!(text), "bench.jsonl");
        item.ground_truth = Some(BTreeMap::from([
            ("department".into(), json!(dept)),
            ("urgency".into(), json!(urg)),
            ("needs_human".into(), json!(human)),
        ]));
        item.metadata.insert("case_id".into(), json!(case_id));
        items.push(item);
    }
    items
}

/// Locks exact byte-for-byte split outputs (`train.jsonl`, `val.jsonl`, `cal.jsonl`, `test.jsonl`)
/// against `main` before the streaming/parallel L1 refactor.
#[test]
fn benchmark_like_split_is_byte_identical_to_main_baseline() {
    let dir = TempDir::new("split_byte_id");
    let schema = three_question_schema();
    let src = dir.0.join("clean.jsonl");
    write_dataset_jsonl(&src, &benchmark_like_dataset()).unwrap();
    let out_dir = dir.0.join("splits");
    let cfg = SplitConfig {
        ratios: SplitRatios::from_csv_str("0.52,0.13,0.15,0.20").unwrap(),
        seed: 7,
        group_col: Some("case_id".into()),
        time_col: None,
        dedup_sim: 0.85,
        dedup_action: lemmata::engine::DedupAction::Group,
        strict: false,
    };
    let manifest = DatasetSplitter::split_to_dir(&cfg, &src, &schema, &out_dir).unwrap();
    let got: BTreeMap<&str, String> = ["train", "val", "cal", "test"]
        .into_iter()
        .map(|s| {
            (
                s,
                file_sha256_hex(&out_dir.join(format!("{s}.jsonl"))).unwrap(),
            )
        })
        .collect();
    // Exact digests locked from `main` (`98f2742`): any streaming/parallel change MUST stay byte-identical.
    assert_eq!(manifest.split_id, "sp_8a33030ece70");
    assert_eq!(manifest.dedup.clusters_found, 75);
    assert_eq!(manifest.dedup.grouped_items, 315);
    assert_eq!(manifest.dedup.max_cluster_size, 75);
    assert_eq!(manifest.splits.len(), 4);
    let expected: BTreeMap<&str, &str> = BTreeMap::from([
        (
            "cal",
            "b82d7a6a5ec3d1dd6a20fe2941c623d7c71cfbe249ba1f783be483dda7773b29",
        ),
        (
            "test",
            "fd370c2c16db7b6eb06632a4a14b493b22378c5f046df86f91f08b0c9e3fdb73",
        ),
        (
            "train",
            "8187b076c7e1c09632e7f14a0c1cea3f6acb80cfd24f8316d716c5b6c35656a9",
        ),
        (
            "val",
            "fbd2ca3af221043991235efe792459551d69c334e92f2045f8b0d301f5926522",
        ),
    ]);
    for (name, want_sha) in expected {
        assert_eq!(got[name], want_sha, "split {name}.jsonl bytes changed");
        assert_eq!(manifest.splits[name].sha256, want_sha, "manifest {name}");
    }
}

/// G1/L1: `dataset import --hf` must keep official Hugging Face splits (`train`, `validation`/`val`,
/// `test`) apart instead of merging them into one file.
#[cfg(unix)]
#[test]
fn hf_import_keeps_official_splits_apart() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new("hf_splits");
    let fake_bin = dir.0.join("bin");
    std::fs::create_dir_all(&fake_bin).unwrap();

    // Stand-in `hf` CLI that populates `--local-dir` with official train/validation/test JSONL shards.
    let hf_script = fake_bin.join("hf");
    std::fs::write(
        &hf_script,
        r#"#!/bin/sh
LOCAL_DIR=""
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--local-dir" ]; then
    LOCAL_DIR="$2"
    shift 2
    continue
  fi
  shift
done
mkdir -p "$LOCAL_DIR/default/train" "$LOCAL_DIR/default/validation" "$LOCAL_DIR/default/test"
printf '{"id":0,"text":"train row zero","label":"billing"}\n{"id":1,"text":"train row one","label":"technical"}\n' > "$LOCAL_DIR/default/train/0000.jsonl"
printf '{"id":0,"text":"val row zero","label":"billing"}\n' > "$LOCAL_DIR/default/validation/0000.jsonl"
printf '{"id":0,"text":"test row zero","label":"technical"}\n{"id":1,"text":"test row one","label":"billing"}\n' > "$LOCAL_DIR/default/test/0000.jsonl"
exit 0
"#,
    )
    .unwrap();
    std::fs::set_permissions(&hf_script, std::fs::Permissions::from_mode(0o755)).unwrap();

    let path_env = format!(
        "{}:{}",
        fake_bin.display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let schema = dir.write(
        "schema.json",
        json!({
            "team": {
                "type": "choice",
                "instructions": "Which team?",
                "criteria": ["billing", "technical"]
            }
        })
        .to_string(),
    );
    let cache = dir.0.join("hf_cache");

    // 1. Output to a directory: writes `train.jsonl`, `val.jsonl`, `test.jsonl`.
    let out_dir = dir.0.join("imported_dir");
    let res = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("PATH", &path_env)
        .args([
            "dataset",
            "import",
            "--hf",
            "acme/demo",
            "--cache-dir",
            cache.to_str().unwrap(),
            "-s",
            schema.to_str().unwrap(),
            "-o",
            out_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(res.status.success(), "hf dir import failed: {stderr}");
    let rep: Value = serde_json::from_slice(&res.stdout).unwrap();
    for (split, expected_rows) in [("train", 2usize), ("val", 1), ("test", 2)] {
        let p = out_dir.join(format!("{split}.jsonl"));
        assert!(p.is_file(), "expected separate split file {}", p.display());
        let content = std::fs::read_to_string(&p).unwrap();
        assert_eq!(content.lines().count(), expected_rows, "{split}");
        assert_eq!(rep["split_outputs"][split]["items"], expected_rows);
    }

    // 2. Output to a `.jsonl` path when multiple official splits exist: must NOT merge into one file;
    // writes `<stem>.<split>.jsonl` siblings instead.
    let out_file = dir.0.join("demo.jsonl");
    let res2 = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("PATH", &path_env)
        .args([
            "dataset",
            "import",
            "--hf",
            "acme/demo",
            "--cache-dir",
            cache.to_str().unwrap(),
            "-s",
            schema.to_str().unwrap(),
            "-o",
            out_file.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    let stderr2 = String::from_utf8_lossy(&res2.stderr);
    assert!(res2.status.success(), "hf file import failed: {stderr2}");
    assert!(
        !out_file.exists(),
        "must not merge official HF splits into one file {}",
        out_file.display()
    );
    for (split, expected_rows) in [("train", 2usize), ("val", 1), ("test", 2)] {
        let p = dir.0.join(format!("demo.{split}.jsonl"));
        assert!(p.is_file(), "expected sibling split file {}", p.display());
        let content = std::fs::read_to_string(&p).unwrap();
        assert_eq!(content.lines().count(), expected_rows, "{split}");
    }

    // 3. Explicit `--split train`: single split still writes directly to `-o`.
    let single_out = dir.0.join("only_train.jsonl");
    let res3 = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .env("PATH", &path_env)
        .args([
            "dataset",
            "import",
            "--hf",
            "acme/demo",
            "--split",
            "train",
            "--cache-dir",
            cache.to_str().unwrap(),
            "-s",
            schema.to_str().unwrap(),
            "-o",
            single_out.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        res3.status.success(),
        "single split failed: {}",
        String::from_utf8_lossy(&res3.stderr)
    );
    assert_eq!(
        std::fs::read_to_string(&single_out)
            .unwrap()
            .lines()
            .count(),
        2
    );
}

/// G1/L1: Atomic writes via temp file + rename leave no stray `.tmp` files and never truncate
/// existing destination files in place.
#[cfg(unix)]
#[test]
fn atomic_writes_replace_inodes_without_in_place_truncation() {
    let dir = TempDir::new("atomic");

    // 1. `write_dataset_jsonl` replaces file atomically (old open fd keeps old contents).
    let target = dir.write("out.jsonl", "old contents\n");
    let old_handle = std::fs::File::open(&target).unwrap();
    let items = vec![DataItem::new("a", json!("hello world"), "src")];
    write_dataset_jsonl(&target, &items).unwrap();
    assert_eq!(
        std::io::read_to_string(old_handle).unwrap(),
        "old contents\n",
        "write_dataset_jsonl truncated destination in place instead of atomic rename"
    );
    assert!(
        std::fs::read_to_string(&target)
            .unwrap()
            .contains("hello world")
    );

    // 2. `dataset split` with a primitive schema writes `dataset_manifest.json` atomically.
    let schema = dir.write(
        "span_schema.json",
        json!({
            "names": {
                "type": "span",
                "instructions": "Find names",
                "unit": "token",
                "labels": ["person"]
            }
        })
        .to_string(),
    );
    let mut rows = String::new();
    for i in 0..20 {
        let text = format!("Customer Alice{i} asked about order number {i} today");
        let label = json!([{"start": 9, "end": 9 + format!("Alice{i}").len(), "label": "person"}]);
        rows.push_str(&format!(
            "{}\n",
            json!({"id": format!("r{i}"), "state": text, "ground_truth": {"names": label}})
        ));
    }
    let data = dir.write("span_data.jsonl", rows);
    let split_dir = dir.0.join("splits");
    std::fs::create_dir_all(&split_dir).unwrap();
    let manifest_path = split_dir.join("dataset_manifest.json");
    std::fs::write(&manifest_path, "previous manifest").unwrap();
    let old_manifest_fd = std::fs::File::open(&manifest_path).unwrap();

    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args([
            "dataset",
            "split",
            "-f",
            data.to_str().unwrap(),
            "-s",
            schema.to_str().unwrap(),
            "-o",
            split_dir.to_str().unwrap(),
            "--no-cal",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "split failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        std::io::read_to_string(old_manifest_fd).unwrap(),
        "previous manifest",
        "dataset_manifest.json was overwritten in place instead of atomically replaced"
    );
    // Ensure no `.tmp` files are left behind in `split_dir`.
    let leftover_tmp: Vec<_> = std::fs::read_dir(&split_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(
        leftover_tmp.is_empty(),
        "leftover tmp files: {leftover_tmp:?}"
    );

    // 3. `dataset doctor --fix` writes output + report atomically without leftover `.tmp`.
    let doc_schema = three_question_schema();
    let doc_in = dir.write(
        "doc_in.jsonl",
        format!(
            "{}\n{}\n",
            json!({"id": "a", "state": "Charged twice on my bill", "ground_truth": {"department": "billing"}}),
            json!({"id": "b", "state": "App crashes on startup", "ground_truth": {"department": "technical"}}),
        ),
    );
    let doc_out = dir.0.join("doc_out/clean.jsonl");
    let mut opts = DoctorOptions::new(&doc_in);
    opts.fix = true;
    opts.out = Some(doc_out.clone());
    doctor::run(&opts, &doc_schema).unwrap();
    let old_clean_fd = std::fs::File::open(&doc_out).unwrap();
    let old_report_fd = std::fs::File::open(dir.0.join("doc_out/doctor_report.json")).unwrap();
    doctor::run(&opts, &doc_schema).unwrap();
    assert!(
        !std::io::read_to_string(old_clean_fd).unwrap().is_empty(),
        "clean.jsonl was truncated in place"
    );
    assert!(
        !std::io::read_to_string(old_report_fd).unwrap().is_empty(),
        "doctor_report.json was truncated in place"
    );
    let doc_tmp: Vec<_> = std::fs::read_dir(dir.0.join("doc_out"))
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(doc_tmp.is_empty(), "leftover doctor tmp files: {doc_tmp:?}");
}

/// Open item: CSV header mixing `;` and `,` (e.g. `id;text;team,notes`) must detect `;`
/// instead of misreading with `,`.
#[test]
fn csv_delimiter_detection_handles_mixed_semicolon_and_comma_header() {
    let dir = TempDir::new("csv_mixed");
    let csv = dir.write(
        "mixed.csv",
        "id;text;team,notes\n1;Hello, world;billing\n2;Need refund, please;sales\n",
    );
    let schema = BTreeMap::from([(
        "team,notes".to_string(),
        Question::new_choice("Which team?", vec!["billing".into(), "sales".into()]),
    )]);
    let cfg = ImportConfig {
        schema: Some(schema),
        strict: true,
        ..ImportConfig::default()
    };
    let (items, report) = DatasetImporter::import(&cfg, &ImportSource::File(csv), None).unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].id, "1");
    assert_eq!(items[0].state_text(), "Hello, world");
    assert_eq!(
        items[0].ground_truth.as_ref().unwrap()["team,notes"],
        json!("billing")
    );
    assert_eq!(items[1].state_text(), "Need refund, please");
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("`;` separates them")),
        "warnings={:?}",
        report.warnings
    );

    // Conversely, a comma-delimited CSV with `;` inside a header name must still use `,`.
    let comma_csv = dir.write(
        "comma.csv",
        "id,text,a;b;c\n1,Hello world,billing\n2,Another row,sales\n",
    );
    let (c_items, _) = DatasetImporter::import(
        &ImportConfig::default(),
        &ImportSource::File(comma_csv),
        None,
    )
    .unwrap();
    assert_eq!(c_items.len(), 2);
    assert_eq!(c_items[0].id, "1");
    assert!(c_items[0].state.as_object().unwrap().contains_key("a;b;c"));
}

/// Open item: `dataset import` must warn/report negative or out-of-bounds span offsets
/// (even when the text is already clean and unchanged) instead of silently passing them.
#[test]
fn import_reports_negative_and_out_of_bounds_span_offsets() {
    let dir = TempDir::new("span_bounds");
    let cases = [
        (
            "negative_start",
            json!({"id": "neg1", "state": "Hello world", "ground_truth": {"names": [{"start": -1, "end": 5, "label": "person"}]}}),
        ),
        (
            "negative_end",
            json!({"id": "neg2", "state": "Hello world", "ground_truth": {"names": [{"start": 0, "end": -3, "label": "person"}]}}),
        ),
        (
            "oob_end",
            json!({"id": "oob1", "state": "Hello world", "ground_truth": {"names": [{"start": 0, "end": 999, "label": "person"}]}}),
        ),
        (
            "inverted",
            json!({"id": "inv1", "state": "Hello world", "ground_truth": {"names": [{"start": 7, "end": 3, "label": "person"}]}}),
        ),
        (
            "mid_utf8_char",
            json!({"id": "utf1", "state": "Zo\u{e9}", "ground_truth": {"names": [{"start": 0, "end": 3, "label": "person"}]}}),
        ),
        (
            "negative_with_cleaning",
            json!({"id": "neg_crlf", "state": "Hello\r\nworld", "ground_truth": {"names": [{"start": -1, "end": 5, "label": "person"}]}}),
        ),
    ];

    for (name, row) in cases {
        let p = dir.write(&format!("{name}.jsonl"), format!("{row}\n"));
        // Non-strict mode: must NOT be silent — warning must mention offsets/bounds!
        let (_, report) = DatasetImporter::import(
            &ImportConfig::default(),
            &ImportSource::File(p.clone()),
            None,
        )
        .unwrap();
        assert!(
            !report.warnings.is_empty(),
            "{name}: dataset import was silent about invalid span offset! warnings={:?}",
            report.warnings
        );
        // Strict mode: must return Err!
        let strict_cfg = ImportConfig {
            strict: true,
            ..ImportConfig::default()
        };
        assert!(
            DatasetImporter::import(&strict_cfg, &ImportSource::File(p), None).is_err(),
            "{name}: strict dataset import should reject invalid span offset"
        );
    }
}

/// Open item: span offset adjustment in `src/engine/primitives/offsets.rs` must be << 1s
/// (instead of 12.6s) for a row with 1,600 turns!
#[test]
fn span_offset_adjustment_for_1600_turns_is_fast() {
    let dir = TempDir::new("offsets_1600");
    let mut text = String::new();
    let mut units = Vec::with_capacity(1600);
    for i in 0..1600usize {
        let start = text.len();
        let line = format!("[T{i:04} USER] Turn {i} with café and CRLF ending\r\n");
        text.push_str(&line);
        let end = text.len();
        units.push(EvidenceUnit {
            id: format!("T{i:04}"),
            label: Some("user".into()),
            error: false,
            char_span: [start, end],
        });
    }
    let row = json!({
        "id": "long_traj",
        "state": text,
        "evidence_units": units,
        "ground_truth": {
            "names": [{"start": 13, "end": 19, "label": "person"}]
        }
    });
    let file = dir.write("long.jsonl", format!("{row}\n"));
    let cfg = ImportConfig {
        normalize_nfc: true,
        ..ImportConfig::default()
    };
    let t0 = Instant::now();
    let (items, _) = DatasetImporter::import(&cfg, &ImportSource::File(file), None).unwrap();
    let elapsed = t0.elapsed();

    assert_eq!(items.len(), 1);
    assert_eq!(items[0].evidence_units.len(), 1600);
    let clean_text = items[0].state_text();
    for (i, u) in items[0].evidence_units.iter().enumerate() {
        let slice = &clean_text[u.char_span[0]..u.char_span[1]];
        assert!(
            slice.starts_with(&format!("[T{i:04} USER]"))
                && slice.ends_with('\n')
                && !slice.contains('\r'),
            "turn {i} misaligned: {slice:?}"
        );
    }
    assert!(
        elapsed.as_secs_f64() < 1.0,
        "1,600-turn offset adjustment took {:.3}s (target << 1.0s)",
        elapsed.as_secs_f64()
    );
}

/// Decompression-bomb check: streaming `.gz` / `.zst` must reject extreme expansion bombs
/// while streaming normal compressed JSONL files cleanly.
#[test]
fn streaming_compressed_jsonl_and_bomb_protection() {
    let dir = TempDir::new("zst_bomb");

    // 1. Valid `.zst` file streams and imports cleanly.
    let mut raw = String::new();
    for i in 0..500 {
        raw.push_str(&format!(
            "{}\n",
            json!({"id": format!("z{i}"), "text": format!("Review number {i} is great"), "label": "positive"})
        ));
    }
    let zst_path = dir.write(
        "valid.jsonl.zst",
        zstd::encode_all(raw.as_bytes(), 1).unwrap(),
    );
    let (items, report) = DatasetImporter::import(
        &ImportConfig::default(),
        &ImportSource::File(zst_path),
        None,
    )
    .unwrap();
    assert_eq!(items.len(), 500);
    assert_eq!(report.imported_items, 500);

    // 2. Extreme compression-ratio bomb (~80 MiB of repeated spaces compresses to ~8 KB in zstd;
    // ratio > 10,000x!) must be rejected without buffering gigabytes.
    let bomb_path = dir.0.join("bomb.jsonl.zst");
    {
        let f = std::fs::File::create(&bomb_path).unwrap();
        let mut enc = zstd::Encoder::new(f, 1).unwrap();
        let chunk = vec![b' '; 1024 * 1024];
        for _ in 0..80 {
            enc.write_all(&chunk).unwrap();
        }
        enc.finish().unwrap();
    }
    let err = DatasetImporter::import(
        &ImportConfig::default(),
        &ImportSource::File(bomb_path),
        None,
    )
    .unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("ratio") || msg.contains("more than") || msg.contains("expands"),
        "expected decompression-bomb rejection, got: {msg}"
    );
}

/// Regression: non-numeric `extract` labels with `{start, end}` fields (e.g. date strings or
/// nested span objects) must NOT be misclassified as malformed byte-offset spans.
#[test]
fn extract_non_numeric_start_end_objects_and_nested_spans_are_preserved() {
    let dir = TempDir::new("extract_start_end");
    let raw = dir.write(
        "extract.jsonl",
        format!(
            "{}\n{}\n",
            json!({
                "id": "dates",
                "state": "Contract runs from 2024-01-01 to 2024-12-31.\r\n",
                "ground_truth": {
                    "window": {"start": "2024-01-01", "end": "2024-12-31"}
                }
            }),
            json!({
                "id": "nested_spans",
                "state": "Hi\u{200B}\r\nAlice met Bob today",
                "ground_truth": {
                    "pair": {
                        "start": {"start": 7, "end": 12, "label": "person"},
                        "end": {"start": 17, "end": 20, "label": "person"}
                    }
                }
            })
        ),
    );
    let cfg = ImportConfig {
        normalize_nfc: true,
        strict: true,
        ..ImportConfig::default()
    };
    let (items, report) = DatasetImporter::import(&cfg, &ImportSource::File(raw), None).unwrap();
    assert_eq!(items.len(), 2);
    assert!(
        report.warnings.is_empty(),
        "unexpected warnings: {:?}",
        report.warnings
    );
    let dates_gt = &items[0].ground_truth.as_ref().unwrap()["window"];
    assert_eq!(dates_gt["start"], "2024-01-01");
    assert_eq!(dates_gt["end"], "2024-12-31");

    // Nested span objects must both be shifted accurately after `\u{200B}\r\n` -> `\n` (-4 bytes).
    let clean_text = items[1].state_text();
    let pair = &items[1].ground_truth.as_ref().unwrap()["pair"];
    let s0 = pair["start"]["start"].as_u64().unwrap() as usize;
    let e0 = pair["start"]["end"].as_u64().unwrap() as usize;
    let s1 = pair["end"]["start"].as_u64().unwrap() as usize;
    let e1 = pair["end"]["end"].as_u64().unwrap() as usize;
    assert_eq!(&clean_text[s0..e0], "Alice");
    assert_eq!(&clean_text[s1..e1], "Bob");
}

/// Regression: valid RFC-4180 comma CSVs whose quoted fields contain semicolons must NOT be
/// misdetected as semicolon-delimited.
#[test]
fn csv_delimiter_keeps_comma_when_semicolons_are_quoted() {
    let dir = TempDir::new("csv_quoted_semi");
    let csv_path = dir.write(
        "quoted.csv",
        "id,\"text;a;b;c\"\n1,\"hello;world;foo;bar\"\n2,\"alpha;beta;gamma;delta\"\n",
    );
    let (items, _) = DatasetImporter::import(
        &ImportConfig::default(),
        &ImportSource::File(csv_path),
        None,
    )
    .unwrap();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].id, "1");
    assert_eq!(
        items[0].state["text;a;b;c"].as_str(),
        Some("hello;world;foo;bar")
    );
    assert_eq!(items[1].id, "2");
    assert_eq!(
        items[1].state["text;a;b;c"].as_str(),
        Some("alpha;beta;gamma;delta")
    );

    // Semicolon CSVs with escaped literal quotes (`24"" monitor`) must stay semicolon-delimited,
    // both with plain semicolon headers and mixed `;`/`,` headers.
    let semi_escaped = dir.write(
        "semi_escaped.csv",
        "id;title;label\n1;\"24\"\" monitor\";tech\n",
    );
    let (items2, _) = DatasetImporter::import(
        &ImportConfig::default(),
        &ImportSource::File(semi_escaped),
        None,
    )
    .unwrap();
    assert_eq!(items2.len(), 1);
    assert_eq!(items2[0].id, "1");
    assert_eq!(items2[0].state["title"].as_str(), Some("24\" monitor"));
    assert_eq!(
        items2[0].ground_truth.as_ref().unwrap()["default"],
        json!("tech")
    );

    let mixed_escaped = dir.write(
        "mixed_escaped.csv",
        "id;text;team,notes\n1;\"24\"\" monitor\";billing\n2;hello, world;tech\n",
    );
    let (items3, _) = DatasetImporter::import(
        &ImportConfig::default(),
        &ImportSource::File(mixed_escaped),
        None,
    )
    .unwrap();
    assert_eq!(items3.len(), 2);
    assert_eq!(items3[0].state["text"].as_str(), Some("24\" monitor"));
    assert_eq!(items3[0].state["team,notes"].as_str(), Some("billing"));
    assert_eq!(items3[1].state["text"].as_str(), Some("hello, world"));
    assert_eq!(items3[1].state["team,notes"].as_str(), Some("tech"));
}

/// Regression: atomic output writers must preserve symlinks (writing through them) and allow
/// special device files like `/dev/null`.
#[cfg(unix)]
#[test]
fn atomic_writes_preserve_symlinks_and_support_dev_null() {
    let dir = TempDir::new("atomic_symlink_devnull");
    let target = dir.write("real_target.jsonl", "old\n");
    let link = dir.0.join("link.jsonl");
    std::os::unix::fs::symlink(&target, &link).unwrap();

    let item = DataItem::new("x1", json!("hello world"), "src");
    write_dataset_jsonl(&link, std::slice::from_ref(&item)).unwrap();
    assert!(
        std::fs::symlink_metadata(&link).unwrap().is_symlink(),
        "write_dataset_jsonl must preserve symlink instead of replacing it with a regular file"
    );
    assert!(std::fs::read_to_string(&target).unwrap().contains("x1"));

    // Writing to `/dev/null` must succeed for both `write_dataset_jsonl` and `import_streaming`.
    let dev_null = std::path::Path::new("/dev/null");
    write_dataset_jsonl(dev_null, std::slice::from_ref(&item)).unwrap();
    let src = dir.write(
        "src.jsonl",
        format!("{}\n", json!({"id": "n1", "text": "ok"})),
    );
    let rep = DatasetImporter::import_streaming(
        &ImportConfig::default(),
        &ImportSource::File(src),
        Some(dev_null),
    )
    .unwrap();
    assert_eq!(rep.imported_items, 1);
}
