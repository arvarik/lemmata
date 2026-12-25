//! `lemmata teacher select`: rank unlabeled pool rows by what a teacher label would teach System 1,
//! drop near-duplicates and rows already in a split, and write the queue that `teacher label`
//! sends (one spec §3 input line per row).

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::datasource::DataItem;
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
pub const RANKING: &str = "rows flagged by more signals first (abstained, defer_risk, conformal_set_size, ensemble_mi, ood_anomaly); equal counts by higher deferral risk; then pool order (with diversity across topics and leakage groups by default)";

/// Estimated 5-gram Jaccard at or above which a row is a near-duplicate (`--near-dup-threshold`).
pub const NEAR_DUP_THRESHOLD: f64 = 0.85;

/// Default similarity threshold at or above which a row is deferred in diversity-aware selection
/// (`--max-similarity`) so distinct cases are picked before repeating similar phrasings.
pub const DEFAULT_MAX_SIMILARITY: f64 = 0.75;

/// Above this deferred pool size, backfill switches from pairwise similarity tracking to O(N)
/// round-robin waves by group count so unbounded selections on large pools stay fast.
const PAIRWISE_BACKFILL_LIMIT: usize = 2_000;

/// Above this kept-set size, exact/near-duplicate and diversity similarity checks switch from
/// linear scans to 16-band LSH + rarest-prefix inverted token posting lists.
const INDEX_SCAN_THRESHOLD: usize = 256;

/// Number of bands in [`MinHashIndex`] (128 permutations = 16 bands x 8 rows).
const LSH_BANDS: usize = 16;

fn is_zero(n: &usize) -> bool {
    *n == 0
}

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
    /// Prefer varied rows across distinct topics and `leakage_group_id` groups before repeating
    /// similar cases.
    pub diverse: bool,
    /// Similarity threshold (0 to 1) at or above which a row is deferred in diversity-aware
    /// selection so distinct cases are picked first.
    pub max_similarity: f64,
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
    /// Whether diversity-aware selection was enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diverse: Option<bool>,
    /// Similarity threshold used for diversity-aware selection, when enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_similarity: Option<f64>,
    /// Rows deferred during the diversity pass because they were similar to or shared a
    /// `leakage_group_id` with a higher-ranked selected row.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub diversity_deferred: usize,
}

/// Rank the pool and write the queue and its summary.
pub fn run(opts: &SelectOptions) -> Result<SelectSummary> {
    if !(opts.near_dup_threshold.is_finite() && (0.0..=1.0).contains(&opts.near_dup_threshold)) {
        bail!("--near-dup-threshold must be between 0 and 1");
    }
    if !(opts.max_similarity.is_finite() && (0.0..=1.0).contains(&opts.max_similarity)) {
        bail!(
            "--max-similarity must be between 0 and 1, not {}",
            opts.max_similarity
        );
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

    // 4. Walk the ranking: drop hard (near-)duplicates, apply diversity-aware deferral (at most
    // one row per similarity cluster and per `leakage_group_id` before backfilling remaining
    // budget), and stop at --max-queries.
    let (kept, near_duplicates, diversity_deferred) = select_diverse(
        &pool,
        ranked,
        opts.max_queries,
        opts.near_dup_threshold,
        opts.diverse,
        opts.max_similarity,
    );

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
        diverse: Some(opts.diverse),
        max_similarity: opts.diverse.then_some(opts.max_similarity),
        diversity_deferred,
    };
    replace_file(&opts.output.with_extension("summary.json"), |out| {
        Ok(serde_json::to_writer_pretty(out, &summary)?)
    })?;
    Ok(summary)
}

/// Deterministic 64-bit FNV-1a hash for normalized tokens.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Sorted, deduplicated hashes of normalized alphanumeric tokens.
fn token_hashes(norm: &str) -> Vec<u64> {
    let mut hashes: Vec<u64> = norm
        .split(|c: char| !c.is_alphanumeric())
        .filter(|tok| !tok.is_empty())
        .map(|tok| fnv1a64(tok.as_bytes()))
        .collect();
    hashes.sort_unstable();
    hashes.dedup();
    hashes
}

/// Ochiai / binary cosine similarity `|A ∩ B| / sqrt(|A| * |B|)` over sorted token hash sets.
fn token_cosine(a: &[u64], b: &[u64]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    inter as f64 / ((a.len() as f64) * (b.len() as f64)).sqrt()
}

/// `metadata.leakage_group_id` as a non-empty key, when present.
fn leakage_group(item: &DataItem) -> Option<String> {
    match item.metadata.get("leakage_group_id")? {
        serde_json::Value::Null => None,
        serde_json::Value::String(s) if s.trim().is_empty() => None,
        serde_json::Value::String(s) => Some(s.clone()),
        other => Some(other.to_string()),
    }
}

struct Candidate {
    pool_idx: usize,
    priority: f64,
    reasons: Vec<String>,
    norm: String,
    sig: Option<[u64; 128]>,
    tokens: Vec<u64>,
    group: Option<String>,
    max_sim: f64,
    /// Number of kept rows already checked for hard near-duplicate against this candidate.
    hard_checked_len: usize,
    /// Number of kept rows already checked for diversity similarity (`max_sim`) against this candidate.
    sim_checked_len: usize,
}

fn minhash_jaccard(a: Option<&[u64; 128]>, b: Option<&[u64; 128]>) -> f64 {
    match (a, b) {
        (Some(sa), Some(sb)) => MinHashIndex::jaccard_estimate(sa, sb),
        _ => 0.0,
    }
}

fn similarity(a: &Candidate, b: &Candidate) -> f64 {
    minhash_jaccard(a.sig.as_ref(), b.sig.as_ref()).max(token_cosine(&a.tokens, &b.tokens))
}

enum Pass1Verdict {
    HardDup,
    DiverseDefer {
        max_sim: f64,
        sim_checked_len: usize,
    },
    Keep,
}

/// Indexed set of kept rows: linear scan for small `kept` (`<= 256`), switching automatically to
/// 16-band MinHash LSH and rarest-prefix inverted token posting lists for large `kept`.
struct KeptIndex {
    kept: Vec<Candidate>,
    seen_exact: HashSet<String>,
    lsh_bands: [HashMap<u64, Vec<usize>>; LSH_BANDS],
    token_postings: HashMap<u64, Vec<usize>>,
    visited: Vec<u32>,
    stamp: u32,
}

impl KeptIndex {
    fn new() -> Self {
        Self {
            kept: Vec::new(),
            seen_exact: HashSet::new(),
            lsh_bands: std::array::from_fn(|_| HashMap::new()),
            token_postings: HashMap::new(),
            visited: Vec::new(),
            stamp: 0,
        }
    }

    fn len(&self) -> usize {
        self.kept.len()
    }

    fn next_stamp(&mut self) -> u32 {
        if self.stamp == u32::MAX {
            self.visited.fill(0);
            self.stamp = 1;
        } else {
            self.stamp += 1;
        }
        self.stamp
    }

    fn push(&mut self, cand: Candidate, index_tokens: bool) {
        let idx = self.kept.len();
        self.seen_exact.insert(cand.norm.clone());
        if let Some(sig) = &cand.sig {
            for (b, table) in self.lsh_bands.iter_mut().enumerate() {
                table
                    .entry(MinHashIndex::band_hash(sig, b))
                    .or_default()
                    .push(idx);
            }
        }
        if index_tokens {
            for &tok in &cand.tokens {
                self.token_postings.entry(tok).or_default().push(idx);
            }
        }
        self.kept.push(cand);
        self.visited.push(0);
    }

    /// True if `norm`/`sig` is an exact duplicate or hard near-duplicate (`>= threshold`) of any
    /// kept row. Uses 16-band LSH once `kept` exceeds [`INDEX_SCAN_THRESHOLD`] and `threshold >= 0.75`.
    fn is_hard_dup(&mut self, norm: &str, sig: Option<&[u64; 128]>, threshold: f64) -> bool {
        if self.seen_exact.contains(norm) {
            return true;
        }
        let Some(s) = sig else {
            return false;
        };
        if self.kept.len() <= INDEX_SCAN_THRESHOLD || threshold < 0.75 {
            return self
                .kept
                .iter()
                .filter_map(|k| k.sig.as_ref())
                .any(|ks| MinHashIndex::jaccard_estimate(s, ks) >= threshold);
        }
        self.lsh_hit(s, threshold).is_some()
    }

    /// Returns the first MinHash Jaccard `>= threshold` among LSH band collisions, if any.
    fn lsh_hit(&mut self, sig: &[u64; 128], threshold: f64) -> Option<f64> {
        let stamp = self.next_stamp();
        for b in 0..LSH_BANDS {
            let hash = MinHashIndex::band_hash(sig, b);
            let Some(bucket) = self.lsh_bands[b].get(&hash) else {
                continue;
            };
            for &k in bucket {
                if self.visited[k] == stamp {
                    continue;
                }
                self.visited[k] = stamp;
                if let Some(ks) = self.kept[k].sig.as_ref() {
                    let j = MinHashIndex::jaccard_estimate(sig, ks);
                    if j >= threshold {
                        return Some(j);
                    }
                }
            }
        }
        None
    }

    /// Exact rarest-prefix inverted-index probe for `token_cosine(tokens, kept[k]) >= threshold`.
    ///
    /// Proof: if `|A ∩ B| / sqrt(|A| * |B|) >= t` with `|A| = m`, since `|B| >= |A ∩ B|` we have
    /// `|A ∩ B| >= ceil(t^2 * m) = L`. By the pigeonhole principle, any qualifying `B` must appear
    /// in the posting list of at least one of the `m - L + 1` rarest tokens of `A`.
    fn token_cosine_hit(&mut self, tokens: &[u64], threshold: f64) -> Option<f64> {
        let m = tokens.len();
        if m == 0 || self.kept.is_empty() {
            return None;
        }
        if threshold <= 0.0 {
            return Some(0.0);
        }
        let required = ((threshold * threshold * m as f64) - 1e-9)
            .ceil()
            .max(1.0)
            .min(m as f64) as usize;
        let prefix_len = m - required + 1;
        let mut by_rarity: Vec<(usize, u64)> = tokens
            .iter()
            .map(|&tok| (self.token_postings.get(&tok).map_or(0, Vec::len), tok))
            .collect();
        if prefix_len < m {
            by_rarity.select_nth_unstable_by_key(prefix_len - 1, |&(len, _)| len);
        }
        let stamp = self.next_stamp();
        for &(_, tok) in &by_rarity[..prefix_len] {
            let Some(postings) = self.token_postings.get(&tok) else {
                continue;
            };
            for &k in postings {
                if self.visited[k] == stamp {
                    continue;
                }
                self.visited[k] = stamp;
                let s = token_cosine(tokens, &self.kept[k].tokens);
                if s >= threshold {
                    return Some(s);
                }
            }
        }
        None
    }

    /// Classify a Pass 1 candidate in a single pass without recomputing MinHash twice or scanning
    /// similarity when `same_group` is already true or `kept` is empty.
    fn check_pass1(
        &mut self,
        cand: &Candidate,
        near_dup_threshold: f64,
        diverse: bool,
        same_group: bool,
        max_similarity: f64,
    ) -> Pass1Verdict {
        if self.seen_exact.contains(&cand.norm) {
            return Pass1Verdict::HardDup;
        }
        if self.kept.is_empty() {
            return Pass1Verdict::Keep;
        }
        if !diverse || same_group {
            return if self.is_hard_dup(&cand.norm, cand.sig.as_ref(), near_dup_threshold) {
                Pass1Verdict::HardDup
            } else if diverse {
                Pass1Verdict::DiverseDefer {
                    max_sim: 0.0,
                    sim_checked_len: 0,
                }
            } else {
                Pass1Verdict::Keep
            };
        }

        // Small kept set: one fused loop computes MinHash once per pair and stops computing
        // token_cosine as soon as a similarity hit >= max_similarity is found.
        if self.kept.len() <= INDEX_SCAN_THRESHOLD {
            let mut max_sim = 0.0_f64;
            let mut deferred_at: Option<usize> = None;
            for (idx, k) in self.kept.iter().enumerate() {
                let mh = minhash_jaccard(cand.sig.as_ref(), k.sig.as_ref());
                if mh >= near_dup_threshold {
                    return Pass1Verdict::HardDup;
                }
                if deferred_at.is_none() {
                    let s = if mh >= max_similarity {
                        mh
                    } else {
                        mh.max(token_cosine(&cand.tokens, &k.tokens))
                    };
                    if s > max_sim {
                        max_sim = s;
                    }
                    if max_sim >= max_similarity {
                        deferred_at = Some(idx + 1);
                        // Without a MinHash signature, no later kept row can trigger HardDup.
                        if cand.sig.is_none() {
                            break;
                        }
                    }
                }
            }
            return match deferred_at {
                Some(checked_len) => Pass1Verdict::DiverseDefer {
                    max_sim,
                    sim_checked_len: checked_len,
                },
                None => Pass1Verdict::Keep,
            };
        }

        // Large kept set: sub-quadratic LSH hard-dup check + LSH / rarest-prefix token check.
        if self.is_hard_dup(&cand.norm, cand.sig.as_ref(), near_dup_threshold) {
            return Pass1Verdict::HardDup;
        }
        if max_similarity <= 0.0 {
            return Pass1Verdict::DiverseDefer {
                max_sim: 0.0,
                sim_checked_len: 0,
            };
        }
        if let Some(s) = cand.sig.as_ref() {
            if max_similarity >= 0.75 {
                if let Some(mh) = self.lsh_hit(s, max_similarity) {
                    return Pass1Verdict::DiverseDefer {
                        max_sim: mh,
                        sim_checked_len: 0,
                    };
                }
            } else if let Some(mh) = self
                .kept
                .iter()
                .filter_map(|k| k.sig.as_ref())
                .map(|ks| MinHashIndex::jaccard_estimate(s, ks))
                .find(|&j| j >= max_similarity)
            {
                return Pass1Verdict::DiverseDefer {
                    max_sim: mh,
                    sim_checked_len: 0,
                };
            }
        }
        if let Some(tc) = self.token_cosine_hit(&cand.tokens, max_similarity) {
            return Pass1Verdict::DiverseDefer {
                max_sim: tc,
                sim_checked_len: 0,
            };
        }
        Pass1Verdict::Keep
    }
}

/// Select up to `max_queries` rows from `ranked`, dropping exact and hard near-duplicates
/// (`>= near_dup_threshold`). When `diverse` is true, Pass 1 picks at most one row per similarity
/// cluster (`>= max_similarity`) and per `leakage_group_id`; Pass 2 fills any remaining budget
/// from deferred non-duplicate rows balanced by group count and lowest similarity to kept items.
fn select_diverse(
    pool: &[DataItem],
    ranked: Vec<(usize, f64, Vec<String>)>,
    max_queries: Option<usize>,
    near_dup_threshold: f64,
    diverse: bool,
    max_similarity: f64,
) -> (Vec<(usize, Vec<String>)>, usize, usize) {
    if max_queries == Some(0) {
        return (Vec::new(), 0, 0);
    }
    let minhash = MinHashIndex::new(42);
    let mut index = KeptIndex::new();
    let mut deferred: Vec<Candidate> = Vec::new();
    let mut group_counts: HashMap<String, usize> = HashMap::new();
    let mut near_duplicates = 0usize;
    let mut diversity_deferred = 0usize;

    // Pass 1: priority order, dropping hard near-duplicates and deferring similar / same-group rows.
    for (pool_idx, priority, reasons) in ranked {
        if max_queries.is_some_and(|m| index.len() >= m) {
            break;
        }
        let norm = normalize_state_for_leakage(&pool[pool_idx].state_text());
        if index.seen_exact.contains(&norm) {
            near_duplicates += 1;
            continue;
        }
        let sig = minhash.signature(&norm);
        let group = if diverse {
            leakage_group(&pool[pool_idx])
        } else {
            None
        };
        let same_group = group.as_ref().is_some_and(|g| group_counts.contains_key(g));
        // Skip token hashing when not needed (no diversity, or first item is always kept unless dup).
        let tokens = if diverse {
            token_hashes(&norm)
        } else {
            Vec::new()
        };
        let mut cand = Candidate {
            pool_idx,
            priority,
            reasons,
            norm,
            sig,
            tokens,
            group,
            max_sim: 0.0,
            hard_checked_len: index.len(),
            sim_checked_len: 0,
        };
        match index.check_pass1(
            &cand,
            near_dup_threshold,
            diverse,
            same_group,
            max_similarity,
        ) {
            Pass1Verdict::HardDup => {
                near_duplicates += 1;
                continue;
            }
            Pass1Verdict::DiverseDefer {
                max_sim,
                sim_checked_len,
            } => {
                cand.max_sim = max_sim;
                cand.hard_checked_len = index.len();
                cand.sim_checked_len = sim_checked_len;
                diversity_deferred += 1;
                deferred.push(cand);
                continue;
            }
            Pass1Verdict::Keep => {}
        }
        if let Some(g) = &cand.group {
            *group_counts.entry(g.clone()).or_insert(0) += 1;
        }
        index.push(cand, diverse);
    }

    // Pass 2: if remaining budget exists after covering all distinct clusters/groups, backfill from
    // deferred rows while still dropping any exact or hard near-duplicates of newly kept rows.
    if diverse && !deferred.is_empty() && max_queries.is_none_or(|m| index.len() < m) {
        if deferred.len() <= PAIRWISE_BACKFILL_LIMIT {
            // One pass against only the kept rows added since deferral: filter out any newly hard
            // duplicates and complete `max_sim` before entering the greedy backfill loop.
            let mut active: Vec<Option<Candidate>> = Vec::with_capacity(deferred.len());
            for mut d in deferred {
                if index.seen_exact.contains(&d.norm) {
                    near_duplicates += 1;
                    continue;
                }
                let mut dup = false;
                for k in &index.kept[d.hard_checked_len..] {
                    if minhash_jaccard(d.sig.as_ref(), k.sig.as_ref()) >= near_dup_threshold {
                        dup = true;
                        break;
                    }
                }
                if dup {
                    near_duplicates += 1;
                    continue;
                }
                for k in &index.kept[d.sim_checked_len..] {
                    let s = similarity(&d, k);
                    if s > d.max_sim {
                        d.max_sim = s;
                    }
                }
                active.push(Some(d));
            }
            let mut remaining = active.len();
            while remaining > 0 && max_queries.is_none_or(|m| index.len() < m) {
                // O(D) scan: all surviving entries are already verified not to be hard dups of `kept`.
                let mut best: Option<(usize, usize, f64, f64, usize)> = None;
                for (idx, slot) in active.iter().enumerate() {
                    let Some(c) = slot.as_ref() else { continue };
                    let cg = c
                        .group
                        .as_ref()
                        .map_or(1, |g| *group_counts.get(g).unwrap_or(&0));
                    let better = match best {
                        None => true,
                        Some((_, bg, b_prio, b_sim, b_pool)) => {
                            cg.cmp(&bg)
                                .then_with(|| b_prio.total_cmp(&c.priority))
                                .then_with(|| c.max_sim.total_cmp(&b_sim))
                                .then_with(|| c.pool_idx.cmp(&b_pool))
                                == std::cmp::Ordering::Less
                        }
                    };
                    if better {
                        best = Some((idx, cg, c.priority, c.max_sim, c.pool_idx));
                    }
                }
                let Some((idx, _, _, _, _)) = best else { break };
                let chosen = active[idx].take().unwrap();
                remaining -= 1;
                if let Some(g) = &chosen.group {
                    *group_counts.entry(g.clone()).or_insert(0) += 1;
                }
                // Incremental O(D) update against only the newly added `chosen`: drop any active
                // candidate that is an exact/hard near-dup of `chosen`, and update `max_sim`.
                for slot in &mut active {
                    let Some(c) = slot.as_mut() else { continue };
                    let mh = minhash_jaccard(c.sig.as_ref(), chosen.sig.as_ref());
                    if c.norm == chosen.norm || mh >= near_dup_threshold {
                        *slot = None;
                        remaining -= 1;
                        near_duplicates += 1;
                        continue;
                    }
                    let s = mh.max(token_cosine(&c.tokens, &chosen.tokens));
                    if s > c.max_sim {
                        c.max_sim = s;
                    }
                }
                index.push(chosen, false);
            }
        } else {
            // Large-pool round-robin waves by group count using the LSH-backed index.
            let mut queue = deferred;
            let mut cap = 2usize;
            while !queue.is_empty() && max_queries.is_none_or(|m| index.len() < m) {
                let mut next_wave = Vec::new();
                for cand in queue {
                    if max_queries.is_some_and(|m| index.len() >= m) {
                        break;
                    }
                    if index.is_hard_dup(&cand.norm, cand.sig.as_ref(), near_dup_threshold) {
                        near_duplicates += 1;
                        continue;
                    }
                    let count = cand
                        .group
                        .as_ref()
                        .map_or(1, |g| *group_counts.get(g).unwrap_or(&0));
                    if count >= cap {
                        next_wave.push(cand);
                        continue;
                    }
                    if let Some(g) = &cand.group {
                        *group_counts.entry(g.clone()).or_insert(0) += 1;
                    }
                    index.push(cand, false);
                }
                queue = next_wave;
                cap += 1;
            }
        }
    }

    let out = index
        .kept
        .into_iter()
        .map(|c| (c.pool_idx, c.reasons))
        .collect();
    (out, near_duplicates, diversity_deferred)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn item(id: &str, text: &str, group: Option<&str>) -> DataItem {
        let mut d = DataItem::new(id, json!({"text": text}), "test");
        if let Some(g) = group {
            d.metadata.insert("leakage_group_id".into(), json!(g));
        }
        d
    }

    #[test]
    fn token_cosine_measures_normalized_overlap() {
        let a = token_hashes(&normalize_state_for_leakage("Refund order 101 please"));
        let b = token_hashes(&normalize_state_for_leakage("refund order 102 please!"));
        assert!((token_cosine(&a, &b) - 0.75).abs() < 1e-12);
        let c = token_hashes(&normalize_state_for_leakage("Database server crashed"));
        assert_eq!(token_cosine(&a, &c), 0.0);
    }

    #[test]
    fn select_diverse_balances_groups_and_backfills_deterministically() {
        let pool = vec![
            item(
                "g1_a",
                "Alpha operations desk ticket pending review",
                Some("g1"),
            ),
            item(
                "g1_b",
                "Legal compliance audit awaiting director signoff",
                Some("g1"),
            ),
            item(
                "g2_a",
                "Sandbox provisioning stalled on domain check",
                Some("g2"),
            ),
            item(
                "g2_b",
                "Partner workspace onboarding needs confirmation",
                Some("g2"),
            ),
            item("s_0", "Invoice double charge on annual billing plan", None),
        ];
        let ranked = vec![
            (0, 1.5, vec!["defer_risk=0.5000".into()]),
            (1, 1.49, vec!["defer_risk=0.4900".into()]),
            (2, 1.48, vec!["defer_risk=0.4800".into()]),
            (3, 1.47, vec!["defer_risk=0.4700".into()]),
            (4, 0.30, vec![]),
        ];
        let (kept, near, deferred) = select_diverse(
            &pool,
            ranked,
            Some(5),
            NEAR_DUP_THRESHOLD,
            true,
            DEFAULT_MAX_SIMILARITY,
        );
        assert_eq!(near, 0);
        assert_eq!(deferred, 2);
        let picked: Vec<&str> = kept.iter().map(|(i, _)| pool[*i].id.as_str()).collect();
        // Pass 1 picks 1 per group + singleton (g1_a, g2_a, s_0), Pass 2 balances g1_b then g2_b.
        assert_eq!(picked, ["g1_a", "g2_a", "s_0", "g1_b", "g2_b"]);
    }

    #[test]
    fn old_select_summary_json_deserializes_without_diversity_fields() {
        let legacy = json!({
            "pool_rows": 10,
            "excluded": {"in_val": 1},
            "near_duplicates": 2,
            "queued": 7,
            "flagged": {"defer_risk": 3},
            "defer_threshold": 0.45,
            "ranking": "legacy",
            "output": "queue.jsonl"
        });
        let s: SelectSummary = serde_json::from_value(legacy).unwrap();
        assert_eq!(s.queued, 7);
        assert_eq!(s.diverse, None);
        assert_eq!(s.max_similarity, None);
        assert_eq!(s.diversity_deferred, 0);
    }

    #[test]
    fn select_diverse_handles_max_similarity_zero_without_inverting_priority() {
        // Item 0 is highest-priority ungrouped; items 1..2 are lower-priority grouped.
        // At max_similarity = 0.0, item 0 must still be selected first in Pass 1 (not deferred!).
        let pool = vec![
            item("top_ungrouped", "Billing invoice discrepancy urgent", None),
            item(
                "low_grouped_1",
                "Technical outage database server",
                Some("g1"),
            ),
            item(
                "low_grouped_2",
                "Customer asks about security audit",
                Some("g2"),
            ),
        ];
        let ranked = vec![
            (0, 1.9, vec!["defer_risk=0.9000".into()]),
            (1, 0.3, vec![]),
            (2, 0.2, vec![]),
        ];
        let (kept, near, deferred) =
            select_diverse(&pool, ranked, Some(3), NEAR_DUP_THRESHOLD, true, 0.0);
        assert_eq!(near, 0);
        assert_eq!(deferred, 2);
        let picked: Vec<&str> = kept.iter().map(|(i, _)| pool[*i].id.as_str()).collect();
        assert_eq!(picked[0], "top_ungrouped");
        assert_eq!(picked.len(), 3);
    }

    #[test]
    fn select_diverse_scales_cleanly_to_10k_rows() {
        // 10,000 rows: 2,500 clusters of 4 near-similar phrasings each, selecting 2,500 rows
        // (exercises both >256 indexed Pass 1 and >2000 large-pool Pass 2 cleanly).
        let mut pool = Vec::with_capacity(10_000);
        let mut ranked = Vec::with_capacity(10_000);
        for cluster in 0..2_500usize {
            for copy in 0..4usize {
                let idx = pool.len();
                let text = format!(
                    "Case c{cluster:04} variant v{copy} domain alpha{cluster:04} beta{cluster:04} gamma{cluster:04} delta{cluster:04} epsilon{cluster:04} zeta{cluster:04}"
                );
                pool.push(item(&format!("r_{cluster}_{copy}"), &text, None));
                let priority = 1.5 - (idx as f64) * 1e-6;
                ranked.push((idx, priority, Vec::new()));
            }
        }
        let started = std::time::Instant::now();
        let (kept, _near, deferred) = select_diverse(
            &pool,
            ranked,
            Some(3_000),
            NEAR_DUP_THRESHOLD,
            true,
            DEFAULT_MAX_SIMILARITY,
        );
        let elapsed = started.elapsed();
        assert_eq!(kept.len(), 3_000);
        assert!(deferred >= 2_500, "expected deferred variants: {deferred}");
        // First 2,500 picks should represent all 2,500 distinct clusters before repeating.
        let first_clusters: HashSet<&str> = kept[..2_500]
            .iter()
            .map(|(i, _)| pool[*i].id.rsplit_once('_').map(|(c, _)| c).unwrap_or(""))
            .collect();
        assert_eq!(first_clusters.len(), 2_500);
        assert!(
            elapsed < std::time::Duration::from_secs(10),
            "10k diversity selection took too long: {elapsed:?}"
        );
    }
}
