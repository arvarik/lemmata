//! `lemmata teacher select`: rank unlabeled pool rows by what a teacher label would teach System 1,
//! drop near-duplicates and rows already in a split, and write the queue that `teacher label`
//! sends (one spec §3 input line per row).

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use crate::engine::cache::{replace_file, write_output};
use crate::engine::conformal::prediction_sets;
use crate::engine::{
    CascadeConfig, CascadeRouter, ClassifierConfig, ConformalProfile, ConformalReport,
    ConsensusEngine, ConsensusStatus, DeferPolicy, LayaClassifier, MinHashIndex, OodDetector,
    ProbeBundle, TrainedInputsFilter, deciding_answers, file_sha256_hex,
    normalize_state_for_leakage, read_dataset_items,
};
use crate::model::{ModelSpec, Question};

/// How rows are ranked, as the summary records it.
pub const RANKING: &str = "rows flagged by more signals first (abstained, defer_risk, conformal_set_size, ensemble_mi, ood_anomaly); equal counts by higher deferral risk; then pool order";

/// Estimated 5-gram Jaccard at or above which a row is a near-duplicate (`--near-dup-threshold`).
pub const NEAR_DUP_THRESHOLD: f64 = 0.85;

/// Options of [`run`].
#[derive(Debug, Clone)]
pub struct SelectOptions {
    pub unlabeled: PathBuf,
    /// Holds `train.jsonl`, `val.jsonl`, `cal.jsonl`, and `test.jsonl` (any that exist).
    pub split_dir: PathBuf,
    pub schema: PathBuf,
    /// System 1: the model whose priors and deferral risk rank the rows...
    pub model: ModelSpec,
    /// ...scoring with this probe bundle, if any.
    pub probe: Option<PathBuf>,
    /// A `defer fit --export-policy` file. Its threshold decides when `defer_risk` flags a row
    /// (default 0.45).
    pub policy: Option<PathBuf>,
    /// A profile from `lemmata conformal fit`.
    pub conformal: Option<PathBuf>,
    /// The mutual-information signal's ensemble: an ensemble file (`ensemble --export-ensemble`),
    /// or comma-separated model specs.
    pub ensemble: Option<String>,
    /// A profile from `lemmata ood fit`.
    pub ood: Option<PathBuf>,
    /// Queue only rows that some signal flags. Otherwise the rows System 1 is surest of fill the
    /// queue up to `max_queries`.
    pub only_flagged: bool,
    pub max_queries: Option<usize>,
    /// Estimated 5-gram Jaccard at or above which a row is a near-duplicate of a higher one.
    pub near_dup_threshold: f64,
    /// Earlier queues: a pool row whose state (exact or normalized) is in one is not queued again.
    pub exclude: Vec<PathBuf>,
    pub output: PathBuf,
}

/// What [`run`] did; also written to `<output stem>.summary.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectSummary {
    pub pool_rows: usize,
    /// Pool rows whose state (exact or normalized) is already in a split: `in_val`, `in_train`, ...
    pub excluded: BTreeMap<String, usize>,
    /// Rows dropped as near-duplicates of a higher-ranked row while the queue filled.
    pub near_duplicates: usize,
    pub queued: usize,
    /// How many queued rows each signal flagged.
    pub flagged: BTreeMap<String, usize>,
    /// The deferral risk above which `defer_risk` flags a row.
    pub defer_threshold: f64,
    pub ranking: String,
    pub output: PathBuf,
}

/// Rank the pool and write the queue and its summary.
pub fn run(opts: &SelectOptions) -> Result<SelectSummary> {
    if !(0.0..=1.0).contains(&opts.near_dup_threshold) {
        bail!("--near-dup-threshold must be between 0 and 1");
    }
    let questions = crate::load_questions_from_file(&opts.schema)?;
    crate::datasource::trajectory::ensure_split_rewrite(&opts.split_dir)?;

    // 1. The splits. A pool that is a split file is refused outright.
    let pool_sha = file_sha256_hex(&opts.unlabeled)?;
    let mut splits = Vec::new();
    for name in ["val", "cal", "test", "train"] {
        let path = opts.split_dir.join(format!("{name}.jsonl"));
        if !path.exists() {
            continue;
        }
        if file_sha256_hex(&path)? == pool_sha {
            bail!(
                "The pool {} is {} byte for byte. Select from unlabeled data, never from a split",
                opts.unlabeled.display(),
                path.display()
            );
        }
        let items = read_dataset_items(&path, &questions)?;
        if name != "train" {
            super::ensure_gold_only(&items, &path)?;
        }
        splits.push((name, TrainedInputsFilter::from_items(&items)));
    }
    if splits.is_empty() {
        bail!(
            "{} holds none of train.jsonl, val.jsonl, cal.jsonl, test.jsonl. Pass the --split-dir of `lemmata dataset split`, so their rows stay out of the queue",
            opts.split_dir.display()
        );
    }
    for path in &opts.exclude {
        let queued = read_dataset_items(path, &questions)?;
        splits.push(("earlier_queue", TrainedInputsFilter::from_items(&queued)));
    }

    // 2. The pool, without rows already in a split.
    // The pool is the one raw input: it gets the whole rewrite, as the split's rows did.
    let pool = crate::engine::read_dataset_items_with(
        &opts.unlabeled,
        &questions,
        Some(crate::datasource::trajectory::raw_input_transform().clone()),
    )?;
    let pool_rows = pool.len();
    let mut excluded = BTreeMap::new();
    let pool: Vec<_> = pool
        .into_iter()
        .filter(|item| {
            let hit = splits.iter().find(|(_, filter)| {
                filter
                    .check_overlap(std::slice::from_ref(item))
                    .has_overlap()
            });
            if let Some((name, _)) = hit {
                *excluded.entry(format!("in_{name}")).or_insert(0) += 1;
            }
            hit.is_none()
        })
        .collect();

    // 3. The signals. An OOD profile fitted with another model is refused before any scoring:
    // that model's energies are not comparable.
    let detector = opts
        .ood
        .as_deref()
        .map(|path| OodDetector::load(path, &opts.model))
        .transpose()?;
    let probe = opts.probe.as_deref().map(ProbeBundle::load).transpose()?;
    let classifier = crate::engine::probe::classifier(&opts.model, probe.as_ref(), None);
    let q_hat = match &opts.conformal {
        Some(path) => Some(load_conformal(path, &questions, classifier.config())?),
        None => None,
    };
    let results = classifier.classify_batch(&pool, &questions)?;
    let ood = match &detector {
        None => Vec::new(),
        // The energy comes from the answers above, so the pool is not scored a second time.
        Some(d) if probe.is_none() && d.reads(&questions) => {
            d.evaluate_answered(&pool, &results, &classifier)?
        }
        // A probe's logits, or another question's, do not compare with the profile's.
        Some(d) => d.evaluate_batch(&pool, &LayaClassifier::with_model_spec(&opts.model))?,
    };
    let defer_threshold = match &opts.policy {
        Some(path) => {
            let policy: DeferPolicy = serde_json::from_str(&std::fs::read_to_string(path)?)
                .with_context(|| format!("{} is not a `defer fit` policy", path.display()))?;
            policy.threshold
        }
        None => CascadeConfig::default().risk_threshold,
    };
    let sets = q_hat.map(|q_hat| prediction_sets(&questions, &q_hat, &results));
    let ensemble = match opts.ensemble.as_deref() {
        None => None,
        Some(arg) => {
            let path = Path::new(arg);
            let engine = if ConsensusEngine::is_ensemble_file(path) {
                ConsensusEngine::load(path)?
            } else {
                ConsensusEngine::new(ModelSpec::parse_list(arg)?)
            };
            Some(engine.evaluate_batch(&pool, &questions)?)
        }
    };

    let mut ranked = Vec::with_capacity(pool.len());
    for (i, (_, res)) in results.iter().enumerate() {
        let decides = deciding_answers(&res.answers);
        let risk = CascadeRouter::risk(res);
        let mut reasons = Vec::new();
        if decides.values().any(|a| a.abstained == Some(true)) {
            reasons.push("abstained".to_string());
        }
        if risk > defer_threshold {
            reasons.push(format!("defer_risk={risk:.4}"));
        }
        if let Some(sets) = &sets {
            let sets = sets[i].iter();
            let sets = sets.filter(|(id, _)| decides.contains_key(id.as_str()));
            let sizes = sets.map(|(_, set)| set.len());
            if let Some(k) = sizes.filter(|&k| k != 1).max_by_key(|k| k.abs_diff(1)) {
                reasons.push(format!("conformal_set_size={k}"));
            }
        }
        if let Some(consensus) = &ensemble {
            let disputed = consensus[i].questions.values().filter(|q| {
                q.status == ConsensusStatus::Disputed && decides.contains_key(q.qid.as_str())
            });
            if let Some(mi) = disputed.map(|q| q.disagreement).reduce(f64::max) {
                reasons.push(format!("ensemble_mi={mi:.4}"));
            }
        }
        if let Some(eval) = ood.get(i).filter(|e| e.is_ood) {
            reasons.push(format!("ood_anomaly={:.4}", eval.anomaly_score));
        }
        ranked.push((i, reasons.len() as f64 + risk, reasons));
    }
    if opts.only_flagged {
        ranked.retain(|(_, _, reasons)| !reasons.is_empty());
    }
    // A stable sort: equal priorities keep pool order.
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    // 4. Walk the ranking: drop (near-)duplicates of kept rows, stop at --max-queries.
    // ponytail: each row is compared with every kept row, O(pool x queue); band the signatures
    // as DatasetSplitter does if queues grow past ~10k rows.
    let minhash = MinHashIndex::new(42);
    let (mut kept, mut kept_sigs, mut seen) = (Vec::new(), Vec::new(), HashSet::new());
    let mut near_duplicates = 0;
    for (i, _, reasons) in ranked {
        if opts.max_queries.is_some_and(|m| kept.len() >= m) {
            break;
        }
        let norm = normalize_state_for_leakage(&pool[i].state_text());
        let sig = minhash.signature(&norm);
        let near = sig.as_ref().is_some_and(|s| {
            kept_sigs
                .iter()
                .any(|k| MinHashIndex::jaccard_estimate(s, k) >= opts.near_dup_threshold)
        });
        if near || !seen.insert(norm) {
            near_duplicates += 1;
            continue;
        }
        kept_sigs.extend(sig);
        kept.push((i, reasons));
    }

    // 5. The queue and its summary.
    let schema = serde_json::to_value(&questions)?;
    let mut lines = String::new();
    let mut flagged = BTreeMap::new();
    for (i, reasons) in &kept {
        for reason in reasons {
            let signal = reason.split('=').next().unwrap_or(reason);
            *flagged.entry(signal.to_string()).or_insert(0) += 1;
        }
        let priors: BTreeMap<_, _> = results[*i]
            .1
            .answers
            .iter()
            .map(|(qid, a)| (qid, &a.probabilities))
            .collect();
        let line = json!({
            "id": pool[*i].id,
            "state": pool[*i].state,
            "schema": schema,
            "system1_priors": priors,
            "escalation_reasons": reasons,
        });
        lines.push_str(&line.to_string());
        lines.push('\n');
    }
    if let Some(parent) = opts.output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    write_output(&opts.output, lines.as_bytes())
        .with_context(|| format!("Cannot write {}", opts.output.display()))?;
    let summary = SelectSummary {
        pool_rows,
        excluded,
        near_duplicates,
        queued: kept.len(),
        flagged,
        defer_threshold,
        ranking: RANKING.to_string(),
        output: opts.output.clone(),
    };
    replace_file(&opts.output.with_extension("summary.json"), |out| {
        Ok(serde_json::to_writer_pretty(out, &summary)?)
    })?;
    Ok(summary)
}

/// The quantile of each question, from a `conformal fit` profile of this System 1. A `conformal
/// --json` report of 0.1 still counts, for every question or as `{question: report}`. It names no
/// model.
fn load_conformal(
    path: &Path,
    questions: &BTreeMap<String, Question>,
    system1: &ClassifierConfig,
) -> Result<BTreeMap<String, f64>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("Failed to read {}", path.display()))?;
    if let Ok(report) = serde_json::from_str::<ConformalReport>(&text) {
        let all = questions.keys().cloned();
        return Ok(all.map(|qid| (qid, report.quantile_threshold)).collect());
    }
    if let Ok(reports) = serde_json::from_str::<BTreeMap<String, ConformalReport>>(&text) {
        let shown = path.display();
        if reports.is_empty() {
            bail!("{shown} is empty. `lemmata conformal fit` writes a profile");
        }
        if let Some(qid) = reports.keys().find(|qid| !questions.contains_key(*qid)) {
            bail!("{shown} has a report for '{qid}', which is not a question of the schema");
        }
        let reports = reports.into_iter();
        return Ok(reports
            .map(|(qid, r)| (qid, r.quantile_threshold))
            .collect());
    }
    let profile = ConformalProfile::load(path)?;
    profile.ensure_fits(system1, questions)?;
    Ok(profile.q_hat)
}
