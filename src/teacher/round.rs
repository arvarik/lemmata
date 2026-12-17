//! `lemmata teacher round`: the flywheel of spec §4. Each round queues the pool rows System 1 is
//! least sure of, has the teacher label them, merges the accepted rows with the gold train rows,
//! refits the probes (Tier 1) and/or distills a fine-tune (Tier 2), and promotes a candidate only
//! when val accuracy and NLL do not get worse. `test.jsonl` only keeps its rows out of the queue.

use std::ffi::OsString;
use std::ops::ControlFlow;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::label::{self, LabelOptions};
use super::select::{self, NEAR_DUP_THRESHOLD, SelectOptions, SelectSummary};
use crate::cli::{TeacherRoundArgs, Tier};
use crate::datasource::DataItem;
use crate::engine::cascade::DeferFit;
use crate::engine::climb::{DEFER_CONFIDENCE, FinetuneArgv};
use crate::engine::ledger::{
    LedgerCascade, LedgerMetrics, LedgerRecord, LedgerTraining, Rates, content_id,
    cost_per_1k_correct, record_run, system1_cost_per_1k, system2_cost_per_1k,
};
use crate::engine::probe::{
    BUNDLE_FILE, POLICY_FILE, ProbeBundle, ProbeFitOptions, RefreshOptions, ValMetrics, classifier,
    refresh, val_gate, val_metrics, write_json,
};
use crate::engine::stats::interpolated_percentile;
use crate::engine::{
    CascadeRouter, ClassifierConfig, TrainedInputsFilter, file_sha256_hex, read_dataset_items,
    write_dataset_jsonl,
};
use crate::finetune::RunOutcome;
use crate::model::{ModelSpec, Question};

/// A round's system: what `-c` loads, the probe bundle it scores with, and its deferral policy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct System {
    pub model: String,
    pub probe: Option<PathBuf>,
    pub policy: Option<PathBuf>,
}

/// A tier's candidate against the champion on val.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gate {
    pub promoted: bool,
    pub reason: String,
    pub candidate: ValMetrics,
}

/// `round_<k>/round.json`; round 0 is the starting system. Written after each step, so a rerun
/// goes on after the last step done, and skips the round once `complete`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Round {
    pub round: u32,
    pub complete: bool,
    /// The pool, splits, schema, and starting model the flywheel runs on.
    pub inputs: String,
    pub gold_rows: usize,
    pub teacher_rows: usize,
    /// Of `train.jsonl`, and of `teacher_rows.jsonl` (empty in round 0).
    pub gold_sha256: String,
    pub teacher_sha256: String,
    /// What this round's labelling and audit cost.
    pub teacher_cost_usd: f64,
    pub training: Option<LedgerTraining>,
    pub tier1: Option<Gate>,
    pub tier2: Option<Gate>,
    /// The champion: the system this round ends with, its val metrics, and its operating point.
    pub system: System,
    pub val: ValMetrics,
    pub cascade: Option<LedgerCascade>,
    /// Its `teacher_round` ledger record.
    pub run_id: Option<String>,
}

impl Round {
    fn label(&self) -> &'static str {
        match (&self.tier1, &self.tier2) {
            _ if self.round == 0 => "base",
            (_, Some(g)) if g.promoted => "tier 2 distill",
            (Some(g), _) if g.promoted => "tier 1 probe",
            _ => "kept",
        }
    }
}

struct Flywheel<'a> {
    a: &'a TeacherRoundArgs,
    questions: std::collections::BTreeMap<String, Question>,
    val: Vec<DataItem>,
    cal: Vec<DataItem>,
    val_sha: String,
    inputs: String,
    rates: Rates,
}

/// Run rounds 1 to `--rounds` after the starting system, skipping the complete ones. Stops early
/// when the teacher budget is spent or the pool has no row left to queue. `Break` carries the
/// checkpoints of Tier 2 training that was interrupted.
pub fn run(a: &TeacherRoundArgs, max_len: Option<u32>) -> Result<ControlFlow<PathBuf, Vec<Round>>> {
    let questions = crate::load_questions_from_file(&a.schema)?;
    crate::datasource::trajectory::ensure_split_rewrite(&a.split_dir)?;
    let split = |name: &str| a.split_dir.join(format!("{name}.jsonl"));
    let held_out = |name: &str| -> Result<Vec<DataItem>> {
        let path = split(name);
        if !path.exists() {
            bail!(
                "{} is missing: each round gates on val.jsonl and calibrates on cal.jsonl",
                path.display()
            );
        }
        let items = read_dataset_items(&path, &questions)?;
        super::ensure_gold_only(&items, &path)?;
        Ok(items)
    };
    let (val, cal) = (held_out("val")?, held_out("cal")?);
    let train = split("train");
    let gold = read_dataset_items(&train, &questions)?;
    let start = match &a.adapter {
        Some(dir) => format!("{}+{}", a.checkpoint.trim(), dir.display()),
        None => a.checkpoint.trim().to_string(),
    };
    let mut shas = Vec::new();
    for path in [
        &a.unlabeled,
        &a.schema,
        &train,
        &split("val"),
        &split("cal"),
        &split("test"),
    ] {
        shas.push(if path.exists() {
            file_sha256_hex(path)?
        } else {
            String::new()
        });
    }
    let fw = Flywheel {
        a,
        val,
        cal,
        val_sha: shas[3].clone(),
        inputs: content_id("flywheel", &(&start, &shas)),
        rates: Rates {
            gpu_hourly_usd: a.ledger.gpu_hourly_usd,
            ..Rates::default()
        },
        questions,
    };

    let r0 = match fw.load(0)? {
        Some(r) => r,
        None => {
            let mut r = Round {
                round: 0,
                complete: true,
                inputs: fw.inputs.clone(),
                gold_rows: gold.len(),
                teacher_rows: 0,
                gold_sha256: shas[2].clone(),
                teacher_sha256: String::new(),
                teacher_cost_usd: 0.0,
                training: None,
                tier1: None,
                tier2: None,
                system: System {
                    model: start,
                    probe: None,
                    policy: None,
                },
                val: ValMetrics::default(),
                cascade: None,
                run_id: None,
            };
            fw.score(&mut r)?;
            fw.save(&r)?;
            r
        }
    };
    let mut rounds = vec![r0];
    for k in 1..=a.rounds {
        match fw.round(k, &rounds, &gold, max_len)? {
            ControlFlow::Continue(Some(r)) => rounds.push(r),
            ControlFlow::Continue(None) => break,
            ControlFlow::Break(checkpoints) => return Ok(ControlFlow::Break(checkpoints)),
        }
    }
    Ok(ControlFlow::Continue(rounds))
}

impl Flywheel<'_> {
    fn dir(&self, k: u32) -> PathBuf {
        self.a.out.join(format!("round_{k}"))
    }

    fn load(&self, k: u32) -> Result<Option<Round>> {
        let path = self.dir(k).join("round.json");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Ok(None);
        };
        let r: Round = serde_json::from_str(&text)
            .with_context(|| format!("{} is not a round record", path.display()))?;
        if r.inputs != self.inputs {
            bail!(
                "{} ran on another pool, split, schema, or starting model. Use another --out",
                self.a.out.display()
            );
        }
        Ok(Some(r))
    }

    fn save(&self, r: &Round) -> Result<()> {
        let dir = self.dir(r.round);
        std::fs::create_dir_all(&dir)?;
        write_json(&dir.join("round.json"), r)
    }

    /// Round `k` after `done`: `None` when it stopped before selecting anything.
    fn round(
        &self,
        k: u32,
        done: &[Round],
        gold: &[DataItem],
        max_len: Option<u32>,
    ) -> Result<ControlFlow<PathBuf, Option<Round>>> {
        let a = self.a;
        let dir = self.dir(k);
        let prev = done.last().context("round 0 comes first")?;
        let mut r = match self.load(k)? {
            Some(r) if r.complete => {
                println!("⏭  Round {k} is complete: skipped");
                return Ok(ControlFlow::Continue(Some(r)));
            }
            Some(r) => r,
            None => {
                let spent: f64 = done.iter().map(|r| r.teacher_cost_usd).sum();
                if let Some(max) = a.max_teacher_usd
                    && spent >= max
                {
                    println!("⏹  The teacher budget is spent: ${spent:.4} of ${max}");
                    return Ok(ControlFlow::Continue(None));
                }
                // 1. Select, leaving out the rows queued in earlier rounds. The queue of an
                // earlier attempt at this round is kept, so label reuses its answers item for item.
                let queue = dir.join("queue.jsonl");
                let selected = match std::fs::read_to_string(queue.with_extension("summary.json")) {
                    Ok(text) => serde_json::from_str::<SelectSummary>(&text)?,
                    Err(_) => select::run(&SelectOptions {
                        unlabeled: a.unlabeled.clone(),
                        split_dir: a.split_dir.clone(),
                        schema: a.schema.clone(),
                        model: ModelSpec::resolve(&prev.system.model, None)?,
                        probe: prev.system.probe.clone(),
                        policy: prev.system.policy.clone(),
                        conformal: None,
                        ensemble: None,
                        ood: None,
                        max_queries: a.max_queries_per_round,
                        near_dup_threshold: NEAR_DUP_THRESHOLD,
                        exclude: (1..k).map(|j| self.dir(j).join("queue.jsonl")).collect(),
                        output: queue.clone(),
                    })?,
                };
                if selected.queued == 0 {
                    println!("⏹  Round {k}: no pool row is left to queue");
                    return Ok(ControlFlow::Continue(None));
                }
                // 2. Label. The val audit runs once: later rounds read its cached result. Label
                // reuses and counts the answers an earlier attempt at this round paid for, so the
                // budget left is what earlier rounds did not spend.
                let labelled = label::run(&LabelOptions {
                    queue: queue.clone(),
                    schema: a.schema.clone(),
                    teacher: a.who.teacher(),
                    max_teacher_usd: a.max_teacher_usd.map(|max| max - spent),
                    min_teacher_confidence: a.min_teacher_confidence,
                    audit_val: a.audit_val_sample.map(|_| a.split_dir.join("val.jsonl")),
                    audit_val_sample: a.audit_val_sample.unwrap_or(0),
                    min_teacher_val_acc: a.min_teacher_val_acc,
                    round: k,
                    output: dir.join("labeled.jsonl"),
                    audit_cache_dir: a.out.join("audit"),
                })?;
                record_run(
                    &a.ledger,
                    &LedgerRecord::from_teacher_label(&labelled, &queue, k)?,
                );
                println!(
                    "🧑‍🏫 Round {k}: {} of {} queued rows labelled, ${:.4}",
                    labelled.accepted, selected.queued, labelled.cost_usd
                );
                // 3. Merge: gold rows, then every teacher row so far whose state no gold row has.
                let gold_filter = TrainedInputsFilter::from_items(gold);
                let mut teacher = Vec::new();
                for j in 1..=k {
                    let path = self.dir(j).join("labeled.jsonl");
                    teacher.extend(
                        read_dataset_items(&path, &self.questions)?
                            .into_iter()
                            .filter(|row| {
                                !gold_filter
                                    .check_overlap(std::slice::from_ref(row))
                                    .has_overlap()
                            }),
                    );
                }
                let teacher_path = dir.join("teacher_rows.jsonl");
                write_dataset_jsonl(&teacher_path, &teacher)?;
                let mut merged = std::fs::read(a.split_dir.join("train.jsonl"))?;
                if merged.last().is_some_and(|b| *b != b'\n') {
                    merged.push(b'\n');
                }
                merged.extend(std::fs::read(&teacher_path)?);
                std::fs::write(dir.join("train_merged.jsonl"), merged)?;
                let r = Round {
                    round: k,
                    complete: false,
                    inputs: self.inputs.clone(),
                    gold_rows: gold.len(),
                    teacher_rows: teacher.len(),
                    gold_sha256: prev.gold_sha256.clone(),
                    teacher_sha256: file_sha256_hex(&teacher_path)?,
                    teacher_cost_usd: labelled.cost_usd,
                    training: None,
                    tier1: None,
                    tier2: None,
                    system: prev.system.clone(),
                    val: prev.val.clone(),
                    cascade: None,
                    run_id: None,
                };
                self.save(&r)?;
                r
            }
        };

        // 4. Tier 1: refit the champion's probes on the merged rows.
        if matches!(a.tier, Tier::One | Tier::Both) && r.tier1.is_none() {
            let out = dir.join("tier1");
            std::fs::create_dir_all(&out)?;
            let bundle = out.join(BUNDLE_FILE);
            if bundle.exists() {
                std::fs::remove_file(&bundle)?;
            }
            if let Some(probe) = &r.system.probe {
                std::fs::copy(probe, &bundle)?;
            }
            let spec = ModelSpec::resolve(&r.system.model, None)?;
            let report = refresh(&RefreshOptions {
                fit: ProbeFitOptions {
                    strategy: ClassifierConfig::with_model_spec(&spec).chunk_strategy,
                    teacher_weight: a.teacher_weight,
                    embedding_cache: Some(a.out.join("embeddings.safetensors")),
                    only: None,
                },
                spec,
                questions: self.questions.clone(),
                split_dir: a.split_dir.clone(),
                teacher_data: vec![dir.join("teacher_rows.jsonl")],
                // Step 6 fits the policy of whichever system wins.
                target_accuracy: None,
                confidence: DEFER_CONFIDENCE,
                max_val_acc_drop: 0.0,
                max_val_nll_rise: 0.0,
                out: out.clone(),
            })?;
            record_run(
                &a.ledger,
                &LedgerRecord::from_refresh(&report, &r.system.model, &a.split_dir, &out)?,
            );
            println!("🧭 Round {k}, tier 1: {}", report.reason);
            if report.promoted {
                r.system.probe = Some(bundle);
                r.val = report.candidate.clone();
            }
            r.tier1 = Some(Gate {
                promoted: report.promoted,
                reason: report.reason,
                candidate: report.candidate,
            });
            self.save(&r)?;
        }

        // 5. Tier 2: fine-tune the base on the merged rows with distillation; val and cal come
        // from the split, and its test.jsonl only guards against overlap.
        if matches!(a.tier, Tier::Two | Tier::Both) && r.tier2.is_none() {
            let out = dir.join("tier2");
            let argv: [OsString; 2] = ["--schema".into(), a.schema.clone().into()];
            let mut ft = FinetuneArgv::try_parse_from(argv)?.run;
            let p = &mut ft.prepare;
            p.split_dir = Some(a.split_dir.clone());
            p.train = Some(dir.join("train_merged.jsonl"));
            p.checkpoint = a.checkpoint.trim().to_string();
            (p.distill_alpha, p.distill_temp, p.teacher_weight) =
                (a.distill_alpha, a.distill_temp, a.teacher_weight);
            p.out = out.clone();
            if a.cpu {
                p.cuda = Some("cpu".into());
            }
            ft.smoke_test = a.smoke_test;
            ft.cpu = a.cpu;
            ft.resume = out.join("checkpoints/last/trainer_state.pt").exists();
            let artifacts = match crate::finetune::run_from_args(&ft, max_len)? {
                RunOutcome::Trained { artifacts, .. } => artifacts,
                RunOutcome::Interrupted { checkpoints } => {
                    return Ok(ControlFlow::Break(checkpoints));
                }
            };
            let model = format!("{}+{}", a.checkpoint.trim(), artifacts.display());
            let clf = classifier(&ModelSpec::resolve(&model, None)?, None, None);
            let (candidate, _) = val_metrics(&clf, &self.val, &self.questions)?;
            let (promoted, reason) = val_gate(&r.val, &candidate, 0.0, 0.0, "system");
            println!("🎓 Round {k}, tier 2: {reason}");
            r.training = LedgerRecord::from_finetune("", &model, &artifacts, &self.rates)?.training;
            if promoted {
                r.system = System {
                    model,
                    probe: None,
                    policy: None,
                };
                r.val = candidate.clone();
            }
            r.tier2 = Some(Gate {
                promoted,
                reason,
                candidate,
            });
            self.save(&r)?;
        }

        // 6. The champion's val metrics and operating point; 7. the ledger record.
        let latencies = self.score(&mut r)?;
        let training_cost = r
            .training
            .as_ref()
            .map_or(0.0, |t| t.estimated_train_cost_usd);
        let gate = |g: &Option<Gate>| {
            g.as_ref()
                .map(|g| json!({"promoted": g.promoted, "reason": g.reason}))
        };
        let config = json!({
            "round": k,
            "tier": a.tier,
            "gold_rows": r.gold_rows,
            "teacher_rows": r.teacher_rows,
            "gold_sha256": r.gold_sha256,
            "teacher_sha256": r.teacher_sha256,
            "teacher_cost_usd": r.teacher_cost_usd,
            "training_cost_usd": training_cost,
            "tier1": gate(&r.tier1),
            "tier2": gate(&r.tier2),
            "probe": r.system.probe,
            "policy": r.system.policy,
            "inputs": r.inputs,
            "rates": self.rates,
        });
        let mut rec = LedgerRecord::new(
            "teacher_round",
            content_id("teacher_round", &(&config, &r.system)),
            r.system.model.clone(),
        );
        rec.parent_run_id = prev.run_id.clone();
        rec.split_sha256 = self.val_sha.clone();
        rec.metrics = LedgerMetrics {
            p50_ms: Some(interpolated_percentile(&latencies, 0.50)),
            p95_ms: Some(interpolated_percentile(&latencies, 0.95)),
            ..LedgerMetrics::from(&r.val)
        };
        rec.cascade = r.cascade.clone();
        rec.training = r.training.clone();
        rec.config = config;
        rec.artifact_dir = Some(dir);
        record_run(&a.ledger, &rec);
        r.run_id = Some(rec.run_id);
        r.complete = true;
        self.save(&r)?;
        Ok(ControlFlow::Continue(Some(r)))
    }

    /// Score `r.system` on val, and with `--target-accuracy` refit its deferral policy on cal
    /// (`round_<k>/defer_policy.json` when one is certified). Returns the val latencies, sorted.
    fn score(&self, r: &mut Round) -> Result<Vec<f64>> {
        let spec = ModelSpec::resolve(&r.system.model, None)?;
        let probe = r
            .system
            .probe
            .as_deref()
            .map(ProbeBundle::load)
            .transpose()?;
        let clf = classifier(&spec, probe.as_ref(), None);
        let (val, mut latencies) = val_metrics(&clf, &self.val, &self.questions)?;
        latencies.sort_by(f64::total_cmp);
        let mean_secs = latencies.iter().sum::<f64>() / latencies.len().max(1) as f64 / 1000.0;
        r.val = val;
        r.system.policy = None;
        r.cascade = match self.a.target_accuracy {
            None => LedgerCascade::keep_all(mean_secs, r.val.accuracy, &self.rates),
            Some(target) => {
                let fit = CascadeRouter::fit(
                    &self.cal,
                    &self.questions,
                    &clf,
                    target,
                    DEFER_CONFIDENCE,
                    self.rates.system2_cost_per_call_usd,
                )?;
                if let Some(policy) = &fit.policy {
                    let path = self.dir(r.round).join(POLICY_FILE);
                    std::fs::create_dir_all(self.dir(r.round))?;
                    write_json(&path, policy)?;
                    r.system.policy = Some(path);
                }
                Some(operating_point(&fit, target, &self.rates))
            }
        };
        Ok(latencies)
    }
}

/// The cascade at `fit`'s policy; without one, System 2 answers every item.
fn operating_point(fit: &DeferFit, target: f64, r: &Rates) -> LedgerCascade {
    if let Some(c) = LedgerRecord::from_defer(fit, "", r).and_then(|rec| rec.cascade) {
        return c;
    }
    let mean_secs =
        fit.latencies_ms.iter().sum::<f64>() / fit.latencies_ms.len().max(1) as f64 / 1000.0;
    let (s1, s2) = (
        system1_cost_per_1k(mean_secs, r),
        system2_cost_per_1k(1.0, r),
    );
    LedgerCascade {
        target_accuracy: target,
        coverage_s1: 0.0,
        deferral_rate: 1.0,
        system1_cost_per_1k_usd: s1,
        system2_cost_per_1k_usd: s2,
        total_cost_per_1k_usd: s1 + s2,
        cost_per_1k_correct_usd: cost_per_1k_correct(s1, s2, 0.0, 0.0, r),
    }
}

/// The flywheel table of spec §4, one row per round from R0.
pub fn flywheel_table(rounds: &[Round], target: Option<f64>) -> String {
    let coverage = match target {
        Some(t) => format!("Certified S1 coverage ({:.0}% target)", t * 100.0),
        None => "Certified S1 coverage".to_string(),
    };
    let mut table = comfy_table::Table::new();
    table.set_header(vec![
        "Round",
        "Gold + Teacher rows",
        "Student val acc",
        &coverage,
        "Deferral rate",
        "Total $/1k correct",
    ]);
    let pct = |v: f64| format!("{:.1}%", v * 100.0);
    for r in rounds {
        // Without a target, System 1 keeps every item and nothing is certified.
        let certified = r.cascade.as_ref().filter(|c| c.target_accuracy > 0.0);
        table.add_row(vec![
            format!("R{} ({})", r.round, r.label()),
            format!("{} + {}", r.gold_rows, r.teacher_rows),
            pct(r.val.accuracy),
            certified.map_or("-".into(), |c| pct(c.coverage_s1)),
            certified.map_or("-".into(), |c| pct(c.deferral_rate)),
            r.cascade
                .as_ref()
                .map_or("-".into(), |c| format!("${:.4}", c.cost_per_1k_correct_usd)),
        ]);
    }
    table.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_uncertified_round_defers_everything() {
        let r = Rates::default();
        let fit = DeferFit {
            labelled_items: 8,
            alpha: 0.0025,
            points: Vec::new(),
            policy: None,
            min_items_needed: 16,
            latencies_ms: vec![10.0, 30.0],
        };
        let c = operating_point(&fit, 0.9, &r);
        assert_eq!((c.coverage_s1, c.deferral_rate), (0.0, 1.0));
        assert!((c.system2_cost_per_1k_usd - 5.0).abs() < 1e-12);
        assert!((c.cost_per_1k_correct_usd - c.total_cost_per_1k_usd / 0.98).abs() < 1e-12);
    }
}
