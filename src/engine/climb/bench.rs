//! What a climb measures: each model on the rows of val that rank it, the leaders again on the
//! rows held out to confirm them, and one run against another. A model answers a row once. What
//! it answered stays in `climb/preds/`, and every later question reads that file.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use serde_json::{Map, Value, json};

use super::{Candidate, ClimbPlan, climb_dir, is_ensemble_file, is_zero_shot, strip_mock};
use crate::datasource::trajectory::{held_rewrite, item_transform};
use crate::datasource::{DataItem, DataSource, FileSource};
use crate::engine::cache::compute_schema_hash;
use crate::engine::calibrate::CalibrationTuner;
use crate::engine::classifier::{ClassifierConfig, LayaClassifier};
use crate::engine::consensus::ConsensusEngine;
use crate::engine::dataset::{
    TrainedInputsFilter, compute_item_set_digest, file_sha256_hex, read_dataset_items, sha256_hex,
};
use crate::engine::eval::{
    EvalEngine, EvalOptions, Evaluation, Predictions, QuestionJudge, cluster_key, read_predictions,
    write_predictions,
};
use crate::engine::ledger::{self, Constraint, LedgerRecord, Metric};
use crate::engine::metrics::{SETS_FOR_FINETUNE, SETS_FOR_STOCK, has_label_sets};
use crate::engine::model_calibration::apply_persisted_calibration;
use crate::engine::paired_eval::{
    MIN_PROMOTE_UNITS, MetricDeltaCi, PairedComparisonSummary, PairedExperimentConfig,
    PairedExperimentReport, PairedExperimentRunner, RegressionCase,
};
use crate::engine::probe::probe_labels;
use crate::engine::slicing::SliceBy;
use crate::finetune::guard_eval_against_training_leakage;
use crate::model::home::weights_sha256;
use crate::model::{Checkpoint, DecisionResult, ModelSpec, Question, QuestionType, native};
use crate::ui::term::{self, ColorMode};

pub(super) type Questions = BTreeMap<String, Question>;

/// How many leaders the held-out rows judge. Each one more makes their verdict less blind.
const CONFIRM_TOP_K: usize = 3;
/// From this many trials on, a climb without held-out rows warns about its champion.
const MANY_TRIALS: usize = 6;
/// Significance level of a win, after the correction for the number of trials.
const ALPHA: f64 = 0.05;

/// Rows of the data, and the file that holds them.
pub(super) struct Rows {
    pub items: Vec<DataItem>,
    pub path: PathBuf,
    pub sha: String,
    /// The ledger's `split_eval`.
    pub name: &'static str,
}

impl Rows {
    fn read(path: PathBuf, questions: &Questions, name: &'static str) -> Result<Self> {
        Ok(Self {
            items: read_dataset_items(&path, questions)?,
            sha: file_sha256_hex(&path)?,
            path,
            name,
        })
    }
}

/// A schema file of a candidate.
pub(super) struct Wording {
    questions: Questions,
    /// SHA-256 of the file.
    pub sha: String,
}

/// A loaded plan with its val and cal items.
pub(super) struct Bench {
    pub plan: ClimbPlan,
    pub questions: Questions,
    schema_sha: String,
    /// The other wordings of `questions`, by the path that the plan names.
    pub wordings: BTreeMap<PathBuf, Wording>,
    pub slice_by: SliceBy,
    /// The rows that rank the candidates. train.py picks its checkpoint on them too.
    pub val: Rows,
    /// The rows of val that ranked and trained nothing (`confirm_fraction`).
    pub held_out: Option<Rows>,
    /// SHA-256 of the whole val split.
    whole_val: String,
    /// Whether a stock model is asked for sets: val decides it, for every command of the climb.
    pub label_sets: bool,
    pub cal: Option<(Vec<DataItem>, String)>,
    /// [`Self::leaks_of_fine_tunes`], for the record of each one.
    pub own_leaks: Option<Value>,
    /// Whether the model of a run is still the one that it scored, by run id.
    current: RefCell<BTreeMap<String, bool>>,
    /// Whether a schema that a run answered asks for this plan's decisions, by its SHA-256.
    same_plan: RefCell<BTreeMap<String, bool>>,
}

impl Bench {
    pub fn load(path: &Path) -> Result<Self> {
        let (mut plan, questions) = ClimbPlan::load(path)?;
        let Some(val) = plan.split("val") else {
            bail!(
                "No val.jsonl in {}: climb scores candidates on it",
                plan.split_dir.display()
            );
        };
        let whole_val = file_sha256_hex(&val)?;
        let (val, held_out) = match plan.confirm_fraction {
            None => (val, None),
            Some(fraction) => {
                let [val, held_out] = hold_out(&plan, &questions, &val, fraction)?;
                plan.val_file = Some(val.clone());
                (val, Some(Rows::read(held_out, &questions, "val_confirm")?))
            }
        };
        let val = Rows::read(val, &questions, "val")?;
        check_metrics(&plan, &questions, &val.items)?;
        let own = plan.stages.iter().flat_map(|s| &s.candidates);
        let own = own.filter_map(|c| c.schema.as_ref());
        let mut wordings = BTreeMap::new();
        for path in plan.stages.iter().flat_map(|s| &s.schemas).chain(own) {
            let other = crate::load_questions_from_file(path)?;
            check_wording(&questions, &other)
                .with_context(|| format!("The plan's schema {}", path.display()))?;
            let (questions, sha) = (other, file_sha256_hex(path)?);
            wordings.insert(path.clone(), Wording { questions, sha });
        }
        let cal = match plan.split("cal") {
            Some(p) => Some((read_dataset_items(&p, &questions)?, file_sha256_hex(&p)?)),
            None => None,
        };
        let judges = val
            .items
            .iter()
            .chain(held_out.iter().flat_map(|r| &r.items));
        // A one-label answer has a micro-F1 only on the rows whose gold label is a set.
        let mut bounds = plan.constraints.iter().map(Constraint::metric);
        let one_in = match plan.objective == Metric::MicroF1 || bounds.any(|m| m == Metric::MicroF1)
        {
            true => SETS_FOR_FINETUNE,
            false => SETS_FOR_STOCK,
        };
        Ok(Self {
            label_sets: has_label_sets(judges, &questions, one_in),
            schema_sha: compute_schema_hash(&questions),
            slice_by: plan.slice_by()?,
            plan,
            questions,
            wordings,
            val,
            held_out,
            whole_val,
            cal,
            own_leaks: None,
            current: RefCell::default(),
            same_plan: RefCell::default(),
        })
    }

    /// A bench with a val split of this SHA-256 and nothing else, to rank records on.
    #[cfg(test)]
    pub fn on_val(plan: ClimbPlan, sha: &str) -> Self {
        Self {
            plan,
            questions: Questions::new(),
            schema_sha: String::new(),
            wordings: BTreeMap::new(),
            slice_by: SliceBy::AutoPrefix,
            val: Rows {
                items: Vec::new(),
                path: PathBuf::new(),
                sha: sha.into(),
                name: "val",
            },
            held_out: None,
            whole_val: String::new(),
            label_sets: false,
            cal: None,
            own_leaks: None,
            current: RefCell::default(),
            same_plan: RefCell::default(),
        }
    }

    /// The rows that judge the runs.
    fn judges(&self) -> impl Iterator<Item = &Rows> {
        std::iter::once(&self.val).chain(&self.held_out)
    }

    /// Refuse the model of an `eval` candidate when it trained on rows that judge it, as `lemmata
    /// eval` does. With `allow`, return why it would be refused, by split, for the run's record.
    pub fn leaks_of(
        &self,
        spec: &str,
        questions: &Questions,
        allow: bool,
    ) -> Result<Option<Value>> {
        let (models, ensemble) = models(spec, &self.plan.ledger)?;
        let mut leaks = Map::new();
        for rows in self.judges() {
            let mut why = BTreeSet::new();
            for model in &models {
                let (file, items) = (Some(rows.path.as_path()), &rows.items);
                let report =
                    guard_eval_against_training_leakage(model, file, items, questions, allow)?;
                why.extend(report.into_iter().flat_map(|r| r.errors));
            }
            for sha in [&self.whole_val, &rows.sha] {
                let fit = ensemble.as_ref().map(|e| e.fit_leakage(sha, allow));
                why.extend(fit.transpose()?.flatten());
            }
            note_leaks(&mut leaks, rows, why);
        }
        Ok((!leaks.is_empty()).then(|| leaks.into()))
    }

    /// Refuse a climb whose fine-tunes or probes would train on rows that judge them, before one is
    /// paid. train.py picks each checkpoint on the rows of val that rank it, so those are in its
    /// val split. They may be nowhere else, and the rows held out nowhere at all. Every declared
    /// `data_variant` training file is checked too. With `allow`, return what [`Self::leaks_of`]
    /// does.
    pub fn leaks_of_fine_tunes(&self, allow: bool) -> Result<Option<Value>> {
        let mut trained = TrainedInputsFilter::default();
        for split in ["train", "cal"] {
            if let Some(path) = self.plan.split(split) {
                let items = read_dataset_items(&path, &self.questions)?;
                trained.extend_from(&TrainedInputsFilter::from_items(&items));
            }
        }
        let mut leaks = Map::new();
        let mut cal_leaks = Vec::new();
        for (variant, path) in self.plan.variant_train_entries() {
            let items = read_dataset_items(path, &self.questions)?;
            let filter = TrainedInputsFilter::from_items(&items);
            if let Some((cal_items, _)) = &self.cal {
                let seen = filter.check_overlap(cal_items);
                let mut ids = seen
                    .exact_overlap_ids
                    .iter()
                    .chain(&seen.normalized_overlap_ids);
                if let Some(id) = ids.next() {
                    let why = format!(
                        "{} rows of cal.jsonl are also in data_variant `{variant}` ({}, e.g. {id}), which contaminates calibration",
                        seen.total_overlapping_items(),
                        path.display()
                    );
                    ensure!(
                        allow,
                        "{why}. Split the data again with `lemmata dataset split`, or pass --allow-leakage to go on and to record it"
                    );
                    cal_leaks.push(why);
                }
            }
            trained.extend_from(&filter);
        }
        if !cal_leaks.is_empty() {
            for w in &cal_leaks {
                crate::ui::warn(&format!("LEAKAGE OVERRIDDEN: {w}"));
            }
            leaks.insert("cal".into(), json!(cal_leaks));
        }
        for rows in self.judges() {
            let seen = trained.check_overlap(&rows.items);
            let mut ids = seen
                .exact_overlap_ids
                .iter()
                .chain(&seen.normalized_overlap_ids);
            let why = ids.next().map(|id| {
                format!(
                    "{} rows of {} are also in what each fine-tune of this climb trains on (e.g. {id}), and they judge it",
                    seen.total_overlapping_items(),
                    rows.path.display()
                )
            });
            ensure!(
                allow || why.is_none(),
                "{}. Split the data again with `lemmata dataset split`, or pass --allow-leakage to go on and to record it",
                why.unwrap_or_default()
            );
            note_leaks(&mut leaks, rows, why);
            // For the rows held out.
            trained.extend_from(&TrainedInputsFilter::from_items(&rows.items));
        }
        Ok((!leaks.is_empty()).then(|| leaks.into()))
    }

    /// The model of run `r`: an ensemble file (stage 3), a fine-tune with the calibration it
    /// trained with, or a stock model with temperatures fit on cal. Call it, and the model, under
    /// [`as_scored`].
    pub fn classifier(&self, r: &LedgerRecord, questions: &Questions) -> Result<LayaClassifier> {
        ensure!(
            self.is_current(r),
            "{} changed since {} scored it, so it is another model now. Put the old one back, or score this one with `lemmata climb run --resume` (an `eval` candidate)",
            r.model_spec,
            r.run_id
        );
        let raw_spec = strip_mock(&r.model_spec);
        if is_ensemble_file(raw_spec) {
            let ensemble = ConsensusEngine::load(Path::new(raw_spec))?;
            for sha in std::iter::once(&self.whole_val).chain(self.judges().map(|rows| &rows.sha)) {
                ensemble.fit_leakage(sha, !r.config[LEAKS].is_null())?;
            }
            return Ok(LayaClassifier::new(ensemble.into_config()));
        }
        if is_probe_record(r) {
            let bundle_path = probe_bundle_path(r, &self.plan.ledger).with_context(|| {
                format!(
                    "Probe run {} has no probe_bundle.json to score with",
                    r.run_id
                )
            })?;
            let bundle = crate::engine::probe::ProbeBundle::load(&bundle_path)?;
            let spec = ModelSpec::locate(raw_spec, None)?;
            return Ok(crate::engine::probe::classifier(&spec, Some(&bundle), None));
        }
        let spec = ModelSpec::resolve_in_file(raw_spec, &self.plan.ledger)?;
        let sets = asked_for_sets(r);
        let mut cfg = ClassifierConfig::with_model_spec(&spec);
        cfg.multi_label |= sets;
        if !spec.is_custom_or_adapted()
            && let Some((cal, _)) = &self.cal
        {
            let tuner = CalibrationTuner::with_model_spec(&spec).with_label_sets(sets);
            let (_, fit) = tuner.fit(cal, questions, "cal")?;
            apply_persisted_calibration(&mut cfg, &fit);
        }
        Ok(LayaClassifier::new(cfg))
    }

    /// Run the model of `r` on `rows` and keep its answers under `run_id`. One item at a time, so
    /// that p95 is what one request takes.
    fn answer(
        &self,
        r: &LedgerRecord,
        questions: &Questions,
        rows: &Rows,
        run_id: &str,
    ) -> Result<Evaluation> {
        let _settings = as_scored(r)?;
        let model = self.classifier(r, questions)?;
        // The first calls load the weights and warm the caches.
        for item in rows.items.iter().take(5) {
            model.classify(&item.state, questions)?;
        }
        let timed = |item: &DataItem| -> Result<(String, DecisionResult)> {
            let start = Instant::now();
            let mut result = model.classify(&item.state, questions)?;
            result.latency_ms = start.elapsed().as_secs_f64() * 1000.0;
            Ok((item.id.clone(), result))
        };
        let results = rows.items.iter().map(timed).collect::<Result<Vec<_>>>()?;
        let options = EvalOptions {
            bootstrap_samples: 0,
            slice_by: Some(self.slice_by.clone()),
            ..EvalOptions::default()
        };
        let evaluation = EvalEngine::new(&model, options)
            .with_data_file(&rows.path)?
            .evaluate_results(&rows.items, questions, &results)?;
        write_predictions(&self.answers_path(run_id, rows), &evaluation.predictions)?;
        Ok(evaluation)
    }

    /// Each val split has its own files: the answers to an older one stay.
    fn answers_path(&self, run_id: &str, rows: &Rows) -> PathBuf {
        let sha = &rows.sha[..rows.sha.len().min(12)];
        let file = format!("{run_id}.{}.{sha}.jsonl", rows.name);
        climb_dir(&self.plan).join("preds").join(file)
    }

    /// `rec` with what the model of run `run_id` scores on `rows`, the schema it answered, and the
    /// settings that [`as_scored`] needs.
    pub fn scored(
        &self,
        mut rec: LedgerRecord,
        run_id: &str,
        questions: &Questions,
        rows: &Rows,
    ) -> Result<LedgerRecord> {
        if rec.config.get(SETTINGS).is_none() {
            rec.config[SETTINGS] = json!({
                "max_len": native::max_len_override(),
                "transform": item_transform().record(),
                "model": fingerprint_record(&rec, &self.plan.ledger)?,
                "label_sets": self.label_sets && is_zero_shot(&rec),
            });
            self.current.borrow_mut().insert(rec.run_id.clone(), true);
        }
        let e = self.answer(&rec, questions, rows, run_id)?;
        if e.report.model.starts_with("mock:") {
            if !rec.model_spec.starts_with("mock:") {
                rec.model_spec = format!("mock:{}", rec.model_spec);
            }
            if let Some(m) = rec.config[SETTINGS]["model"].as_str()
                && !m.starts_with("mock:")
            {
                rec.config[SETTINGS]["model"] = json!(format!("mock:{m}"));
            }
        }
        let mut rec = rec.with_eval(&e.report, &self.plan.rates);
        rec.split_eval = rows.name.into();
        rec.split_sha256 = rows.sha.clone();
        let sha = compute_schema_hash(questions);
        let path = climb_dir(&self.plan)
            .join("schemas")
            .join(format!("{}.json", &sha[..12]));
        if !path.exists() {
            write_whole(&path, &(serde_json::to_string_pretty(questions)? + "\n"))?;
        }
        rec.schema_path = Some(path);
        rec.schema_sha256 = Some(sha);
        Ok(rec)
    }

    /// The questions as `cand` is asked them.
    pub fn questions_for(&self, cand: &Candidate) -> &Questions {
        match &cand.schema {
            Some(path) => &self.wordings[path].questions,
            None => &self.questions,
        }
    }

    /// The SHA-256 of the schema that `r` answered. An older record does not say: the plan's.
    pub fn schema_of<'a>(&'a self, r: &'a LedgerRecord) -> &'a str {
        r.schema_sha256.as_deref().unwrap_or(&self.schema_sha)
    }

    /// The questions that `r` answered. The plan's schema may have changed since.
    pub fn questions_of(&self, r: &LedgerRecord) -> Result<Questions> {
        let (Some(path), Some(sha)) = (&r.schema_path, &r.schema_sha256) else {
            return Ok(self.questions.clone());
        };
        if *sha == self.schema_sha {
            return Ok(self.questions.clone());
        }
        let questions = crate::load_questions_from_file(path)
            .with_context(|| format!("Cannot read the schema that {} answered", r.run_id))?;
        ensure!(
            compute_schema_hash(&questions) == *sha,
            "{} changed since {} answered it (it was SHA-256 {sha}). Restore the file, or run the candidate again",
            path.display(),
            r.run_id
        );
        Ok(questions)
    }

    /// What `r` answered on `rows`: from its file, or by running its model when the file is not
    /// there or is about other rows or questions.
    pub fn answers(&self, r: &LedgerRecord, rows: &Rows) -> Result<Predictions> {
        ensure!(
            r.split_sha256 == self.val.sha,
            "{} was scored on other rows ({}, SHA-256 {}) than this plan's val split has now ({}). Put the old split back, or score it on this one with `lemmata climb run`",
            r.run_id,
            r.split_eval,
            r.split_sha256,
            self.val.sha
        );
        let questions = self.questions_of(r)?;
        let path = self.answers_path(&r.run_id, rows);
        if path.exists() {
            match read_predictions(&path) {
                Ok(p)
                    if p.header.schema_sha256 == compute_schema_hash(&questions)
                        && p.header.items_sha256 == compute_item_set_digest(&rows.items)
                        && p.rows
                            .iter()
                            .map(|r| &r.id)
                            .eq(rows.items.iter().map(|i| &i.id)) =>
                {
                    return Ok(p);
                }
                Ok(_) => {}
                Err(e) => eprintln!(
                    "{}",
                    term::warn(
                        &format!("{e:#}. Running {} again", r.model_spec),
                        ColorMode::for_stderr()
                    )
                ),
            }
        }
        let e = self.answer(r, &questions, rows, &r.run_id)?;
        native::release_models();
        Ok(e.predictions)
    }

    /// Whether the model that `r` scored is still the one at its path. Says it once if not. One
    /// that is gone shows when it must run.
    pub fn is_current(&self, r: &LedgerRecord) -> bool {
        let mut known = self.current.borrow_mut();
        *known.entry(r.run_id.clone()).or_insert_with(|| {
            let same = changed(r, &self.plan.ledger).is_none();
            if !same {
                eprintln!(
                    "{}",
                    term::warn(
                        &format!(
                            "{} changed since {} scored it, so that run cannot be the champion",
                            r.model_spec, r.run_id
                        ),
                        ColorMode::for_stderr()
                    )
                );
            }
            same
        })
    }

    /// The models scored on this val split, best first by the plan's objective, those that break
    /// one of its constraints last. A recipe's seeds count as one. Smoke tests, in-sample scores,
    /// and answers to other questions are left out.
    pub fn ranked(&self, records: &[LedgerRecord]) -> Vec<LedgerRecord> {
        self.ranked_inner(records, false)
    }

    /// Like [`Self::ranked`], but includes `smoke_test` runs so `climb run --smoke-test` can
    /// exercise downstream `top_k_from_previous` and `learning_curve` stages end-to-end without
    /// admitting smoke-test runs into normal leaderboards or champions.
    pub fn ranked_for_smoke_test(&self, records: &[LedgerRecord]) -> Vec<LedgerRecord> {
        self.ranked_inner(records, true)
    }

    fn ranked_inner(
        &self,
        records: &[LedgerRecord],
        include_smoke_tests: bool,
    ) -> Vec<LedgerRecord> {
        let by = self.plan.objective;
        // train.py measures before the calibration, so its numbers do not compare with lemmata's.
        let scored = records
            .iter()
            .filter(|r| {
                r.split_sha256 == self.val.sha && self.is_trial_inner(r, include_smoke_tests)
            })
            .filter(|r| r.config["eval_source"] != "train_py_val")
            // Asked in the other form, a stock model has other numbers: before the plan used
            // `micro_f1`, or by an older lemmata.
            .filter(|r| !is_zero_shot(r) || asked_for_sets(r) == self.label_sets)
            .cloned()
            .collect();
        let mut scored = ledger::fold_seeds(scored, by, &self.plan.constraints);
        scored.retain(|r| by.of(r).is_some());
        ledger::sort_records(&mut scored, by);
        // Stable: each kind stays in order.
        scored.sort_by_key(|r| !self.keeps_constraints(r));
        scored
    }

    /// The runs that count as looks at this val split. One that was pruned lost there too.
    pub fn trials<'a>(
        &'a self,
        records: &'a [LedgerRecord],
    ) -> impl Iterator<Item = &'a LedgerRecord> {
        let here = |r: &&LedgerRecord| r.split_sha256 == self.val.sha && self.is_trial(r);
        records.iter().filter(here)
    }

    /// Whether `r` was ranked for this plan's decisions, on any rows.
    fn is_trial(&self, r: &LedgerRecord) -> bool {
        self.is_trial_inner(r, false)
    }

    fn is_trial_inner(&self, r: &LedgerRecord, include_smoke_tests: bool) -> bool {
        let is_climb_probe = r.kind == "probe" && r.config["probe_bundle"].is_string();
        (matches!(r.kind.as_str(), "climb" | "finetune" | "climb_pruned") || is_climb_probe)
            // A smoke test trains a few steps: it only shows the run works.
            && (include_smoke_tests || r.config["smoke_test"] != json!(true))
            && !r.is_in_sample()
            && self.is_same_plan(r)
    }

    /// Whether `r` answered this plan's decisions, maybe in other words. Says it once when the file
    /// of its schema is not there to tell.
    fn is_same_plan(&self, r: &LedgerRecord) -> bool {
        let sha = self.schema_of(r);
        if sha == self.schema_sha {
            return true;
        }
        let mut known = self.same_plan.borrow_mut();
        *known.entry(sha.to_string()).or_insert_with(|| {
            let own = self.questions_of(r).inspect_err(|e| {
                eprintln!(
                    "{}",
                    term::warn(
                        &format!("{e:#}. The runs that answered it are not ranked"),
                        ColorMode::for_stderr()
                    )
                );
            });
            own.is_ok_and(|q| same_decisions(&q, &self.questions).is_ok())
        })
    }

    /// Stop when a model that was scored has no value for the objective or a constraint: the data
    /// is why, so no other run would have one.
    pub fn check_measured(&self, r: &LedgerRecord) -> Result<()> {
        let constraints = self.plan.constraints.iter().map(Constraint::metric);
        for metric in std::iter::once(self.plan.objective).chain(constraints) {
            // A model that is never right has no cost per right answer.
            ensure!(
                metric.of(r).is_some() || metric == Metric::CostPer1kCorrect,
                "{} was scored, but this val split gives no {metric}. An AUC needs answers of both classes, worst_slice_* a slice of {} labelled answers (`slice_by`), and every metric labelled rows",
                r.run_id,
                ledger::MIN_SLICE_ANSWERS
            );
        }
        Ok(())
    }

    pub fn keeps_constraints(&self, r: &LedgerRecord) -> bool {
        self.plan.constraints.iter().all(|c| c.holds(r))
    }

    /// The best `n` models on val that keep the constraints and can still ship.
    fn leaders(&self, records: &[LedgerRecord], n: usize) -> Vec<LedgerRecord> {
        let ranked = self.ranked(records).into_iter();
        let can_ship = |r: &LedgerRecord| self.keeps_constraints(r) && self.is_current(r);
        ranked.filter(can_ship).take(n).collect()
    }

    /// The best model on val that keeps the constraints.
    pub fn leader(&self, records: &[LedgerRecord]) -> Option<LedgerRecord> {
        self.leaders(records, 1).pop()
    }

    /// The best stock model on val other than `than`.
    pub fn zero_shot(&self, records: &[LedgerRecord], than: &str) -> Option<LedgerRecord> {
        let mut ranked = self.ranked(records).into_iter();
        ranked.find(|r| r.run_id != than && is_zero_shot(r) && self.is_current(r))
    }

    /// The objective of `r`: the mean that ranks it, and its own, when it stands for several seeds.
    pub fn show(&self, r: &LedgerRecord) -> String {
        let by = self.plan.objective;
        let show = |v: Option<f64>| v.map_or("-".into(), |v| by.show(v));
        match &r.seeds {
            Some(s) => format!(
                "{} (the mean of {} seeds, {} itself)",
                show(by.of(r)),
                s.run_ids.len(),
                show(by.of_run(r))
            ),
            None => show(by.of(r)),
        }
    }

    fn no_champion(&self, records: &[LedgerRecord]) -> String {
        let ranked = self.ranked(records);
        if ranked.is_empty() {
            return "No run on this plan's val split yet: `lemmata climb run` first".into();
        }
        if ranked.iter().any(|r| self.keeps_constraints(r)) {
            return "The model of every run that could be the champion changed since. `lemmata climb run --resume` scores the `eval` candidates again".into();
        }
        let bounds: Vec<String> = self
            .plan
            .constraints
            .iter()
            .map(|c| c.to_string())
            .collect();
        format!(
            "No run on this plan's val split keeps its constraints ({}). `lemmata climb board` shows how far off they are",
            bounds.join(", ")
        )
    }

    /// The run to ship: the leader, or the best of the leaders on the held-out rows when the plan
    /// has them.
    pub fn champion(&self) -> Result<LedgerRecord> {
        let records = ledger::read(&self.plan.ledger)?;
        let Some(leader) = self.leader(&records) else {
            bail!(self.no_champion(&records));
        };
        match &self.held_out {
            Some(rows) => Ok(self.confirmed(&records, rows)?.swap_remove(0).0),
            None => Ok(leader),
        }
    }

    /// The leaders and the best stock model, each with its record on the held-out `rows`, best
    /// first there, and one that breaks a constraint last. One that has no record yet is scored
    /// now.
    fn confirmed(
        &self,
        records: &[LedgerRecord],
        rows: &Rows,
    ) -> Result<Vec<(LedgerRecord, LedgerRecord)>> {
        let mut runs = self.leaders(records, CONFIRM_TOP_K);
        if let Some(stock) = self.zero_shot(records, "")
            && runs.iter().all(|r| r.run_id != stock.run_id)
        {
            runs.push(stock);
        }
        let mut confirmed = Vec::new();
        for run in runs {
            let known = records.iter().find(|r| {
                r.kind == "climb_confirm"
                    && r.split_sha256 == rows.sha
                    && r.parent_run_id.as_ref() == Some(&run.run_id)
            });
            let rec = match known {
                Some(r) => r.clone(),
                None => {
                    println!(
                        "  {} on the {} rows held out of val",
                        run.run_id,
                        rows.items.len()
                    );
                    let id = ledger::content_id("confirm", &(&run.run_id, &rows.sha));
                    let mut rec = LedgerRecord::new("climb_confirm", id, run.model_spec.as_str());
                    for key in [SETTINGS, LEAKS, "probe_bundle"] {
                        if let Some(v) = run.config.get(key) {
                            rec.config[key] = v.clone();
                        }
                    }
                    rec.artifact_dir = run.artifact_dir.clone();
                    let questions = self.questions_of(&run)?;
                    let mut rec = self.scored(rec, &run.run_id, &questions, rows)?;
                    rec.parent_run_id = Some(run.run_id.clone());
                    rec.search_trials_count = Some(self.trials(records).count());
                    ledger::append(&self.plan.ledger, &rec)?;
                    native::release_models();
                    rec
                }
            };
            confirmed.push((run, rec));
        }
        let by = self.plan.objective;
        let gain = |r: &LedgerRecord| by.of(r).map_or(f64::NEG_INFINITY, |v| by.gain(v));
        confirmed.sort_by(|a, b| gain(&b.1).total_cmp(&gain(&a.1)));
        // The stock model is here to compare with, also when it breaks a bound. Stable, so the
        // rest stays in order.
        confirmed.sort_by_key(|(run, _)| !self.keeps_constraints(run));
        Ok(confirmed)
    }

    /// Run `b` against run `a` on `rows`, item by item, from what each answered.
    fn paired(
        &self,
        a: &LedgerRecord,
        b: &LedgerRecord,
        rows: &Rows,
        config: &PairedExperimentConfig,
    ) -> Result<PairedExperimentReport> {
        let (a_answers, b_answers) = (self.answers(a, rows)?, self.answers(b, rows)?);
        let questions = &a_answers.header.questions;
        same_decisions(questions, &b_answers.header.questions)
            .with_context(|| format!("Cannot compare {} with {}", a.run_id, b.run_id))?;
        PairedExperimentRunner::evaluate_precomputed_pair(
            config,
            &a.run_id,
            &b.run_id,
            &served_config(&a_answers),
            &served_config(&b_answers),
            &as_served(&a_answers, questions),
            &as_served(&b_answers, questions),
            &rows.items,
            None,
            questions,
        )
    }

    /// Whether `b` beats `a` on `rows` by more than chance, when `tests` runs could have been the
    /// one that looks best. By Bonferroni's correction: the p-value times `tests`.
    pub fn verdict(
        &self,
        a: &LedgerRecord,
        b: &LedgerRecord,
        rows: &Rows,
        tests: usize,
    ) -> Result<String> {
        let config = PairedExperimentConfig {
            bootstrap_samples: 0,
            // Enough that the smallest p-value stays under ALPHA after the correction.
            permutations: 2000.max(40 * tests),
            ..PairedExperimentConfig::default()
        };
        let report = self.paired(a, b, rows, &config)?;
        let (metric, change, p) = tested(&report.primary, self.plan.objective);
        let p = (p * tests as f64).min(1.0);
        let better = (change.delta > 0.0) == change.higher_is_better;
        let enough = change.units >= MIN_PROMOTE_UNITS;
        let what = match (p < ALPHA && enough, better) {
            (false, _) => "statistically tied",
            (true, true) => "significant win",
            (true, false) => "significant loss",
        };
        let on = match metric == self.plan.objective {
            true => String::new(),
            false => format!(" on {metric}"),
        };
        let few = match enough {
            true => String::new(),
            false => format!(", {} units are too few for a win", change.units),
        };
        Ok(format!(
            "{what}{on}, p = {p:.3} for {tests} trial{}{few}",
            if tests == 1 { "" } else { "s" }
        ))
    }

    /// `rec` against the leader before it, for the run's output.
    pub fn progress(&self, id: &str, rec: &LedgerRecord, records: &[LedgerRecord]) -> String {
        let by = self.plan.objective;
        let (before, mut after) = (self.leader(records), records.to_vec());
        after.push(rec.clone());
        let trials = self.trials(&after).count();
        let leads = self.leader(&after).is_some_and(|l| l.run_id == rec.run_id);
        let score = by.of(rec).unwrap_or_default();
        let head = format!("{id}: val {by} {}", by.show(score));
        let color = ColorMode::for_stdout();
        let Some(best) = before else {
            return match leads {
                true => term::pass(&format!("{head}, the first champion"), color),
                false => format!("  {head}{}", self.broken(rec)),
            };
        };
        let than = by.of(&best).unwrap_or_default();
        let verdict = self
            .verdict(&best, rec, &self.val, trials)
            .unwrap_or_else(|e| format!("not compared: {e:#}"));
        let change = by.show_change(than, score);
        match leads {
            true => term::pass(
                &format!(
                    "{head}, the new champion ({change} over {}, {verdict})",
                    best.run_id
                ),
                color,
            ),
            false => format!(
                "  {head} ({change} against the champion {}, {}, {verdict}){}",
                best.run_id,
                self.show(&best),
                self.broken(rec)
            ),
        }
    }

    /// The constraints that `r` breaks, with what it has.
    fn broken(&self, r: &LedgerRecord) -> String {
        let broken: Vec<String> = self
            .plan
            .constraints
            .iter()
            .filter(|c| !c.holds(r))
            .map(|c| {
                let has = c.metric().of_run(r);
                format!(
                    "{c} ({})",
                    has.map_or("not measured".into(), |v| c.metric().show(v))
                )
            })
            .collect();
        match broken.is_empty() {
            true => String::new(),
            false => format!(", breaks {}", broken.join(", ")),
        }
    }

    /// What the climb found, and how far to trust it.
    pub fn closing(&self) -> Result<String> {
        let by = self.plan.objective;
        let records = ledger::read(&self.plan.ledger)?;
        let trials = self.trials(&records).count();
        if trials == 0 {
            return Ok(String::new());
        }
        let color = ColorMode::for_stdout();
        if self.leader(&records).is_none() {
            return Ok(format!(
                "\n{}",
                term::warn(&self.no_champion(&records), color)
            ));
        }
        let champion = self.champion()?;
        // With what `champion` added.
        let records = ledger::read(&self.plan.ledger)?;
        let mut out = String::new();
        let leaked = |run: &LedgerRecord, rows: &Rows| run.config[LEAKS].get(rows.name).is_some();
        let (rows, tests, score) = match &self.held_out {
            None => (&self.val, trials, champion.clone()),
            Some(rows) => {
                let confirmed = self.confirmed(&records, rows)?;
                // Every model that these rows ever judged could have been the best on them, not
                // only the leaders of now. A run that another cut of val ranked, or all of it, may
                // have met them there. After a new val file that counts too many, which is safe.
                let (mut models, mut ranked) = (BTreeSet::new(), false);
                for r in &records {
                    if r.kind == "climb_confirm" && self.is_same_plan(r) {
                        models.extend(r.parent_run_id.as_deref());
                    } else if r.split_eval == "val"
                        && r.split_sha256 != self.val.sha
                        && self.is_trial(r)
                    {
                        ranked = true;
                        models.insert(r.trained_run());
                    }
                }
                let trained = confirmed.iter().any(|(run, _)| leaked(run, rows));
                let says = match (ranked, trained) {
                    (false, false) => "that ranked and trained none of them",
                    (false, true) => "that ranked none of them",
                    (true, _) => {
                        "held out now. Runs in this ledger were ranked on other rows of val before, so these rows may not be new to it"
                    }
                };
                out += &format!("\nOn {} val rows {says}:\n", rows.items.len());
                for (run, rec) in &confirmed {
                    out += &format!(
                        "   {}: {by} {} (it ranked with {}){}{}\n",
                        run.run_id,
                        self.show(rec),
                        self.show(run),
                        self.broken(run),
                        if leaked(run, rows) {
                            ", and it trained on some of them"
                        } else {
                            ""
                        }
                    );
                }
                (rows, models.len(), confirmed[0].1.clone())
            }
        };
        let against = match self.zero_shot(&records, &champion.run_id) {
            Some(stock) => {
                let verdict = self.verdict(&stock, &champion, rows, tests);
                let verdict = verdict.unwrap_or_else(|e| format!("not compared: {e:#}"));
                format!(". Against the stock model {}: {verdict}", stock.run_id)
            }
            None => String::new(),
        };
        out += &format!(
            "\n{}",
            term::pass(
                &format!(
                    "{}: {by} {}, the best of {trials} run{}{against}.",
                    champion.run_id,
                    self.show(&score),
                    if trials == 1 { "" } else { "s" },
                ),
                color
            )
        );
        if self.judges().any(|rows| leaked(&champion, rows)) {
            out += &format!(
                "\n{}",
                term::warn(
                    &format!(
                        "{} trained on rows that judge it (--allow-leakage), so its score says little about new data.",
                        champion.run_id
                    ),
                    color
                )
            );
        }
        if self.held_out.is_none() && trials >= MANY_TRIALS {
            out += &format!(
                "\n{}",
                term::warn(
                    &format!(
                        "{trials} runs were ranked on the same {} val items, so the best score is partly luck, and new data will show less. Set \"confirm_fraction\": 0.3 in the plan to judge the leaders on val rows that ranked and trained none of them.",
                        self.val.items.len()
                    ),
                    color
                )
            );
        }
        Ok(out)
    }

    /// Run `a` against run `b` on val, with what `b` newly gets right and its surest mistakes.
    pub fn diff(&self, a: &LedgerRecord, b: &LedgerRecord) -> Result<ClimbDiff> {
        let config = PairedExperimentConfig {
            slice_by: Some(self.slice_by.clone()),
            ..PairedExperimentConfig::default()
        };
        // The other way round, `b`'s regressions are the items it fixed.
        let once = PairedExperimentConfig {
            bootstrap_samples: 0,
            permutations: 0,
            ..PairedExperimentConfig::default()
        };
        let answers = self.answers(b, &self.val)?;
        let mut wrong = answers.judged()?.0;
        wrong.retain(|j| !j.judged.correct);
        wrong.sort_by(|x, y| y.judged.confidence.total_cmp(&x.judged.confidence));
        let confident_errors = wrong.iter().take(config.top_regressions).map(|j| {
            let row = &answers.rows[j.row];
            let answer = &row.answers[j.question_id];
            ConfidentError {
                item_id: row.id.clone(),
                question_id: j.question_id.to_string(),
                predicted: answer.predicted.clone(),
                gold: answer.gold.clone().unwrap_or_default(),
                confidence: j.judged.confidence,
            }
        });
        Ok(ClimbDiff {
            diff: self.paired(a, b, &self.val, &config)?,
            newly_fixed: self.paired(b, a, &self.val, &once)?.primary.top_regressions,
            confident_errors: confident_errors.collect(),
        })
    }

    /// The cal split and its SHA-256, which stage 3 fits on.
    pub fn cal(&self) -> Result<(&[DataItem], &str)> {
        let (items, sha) = self.cal.as_ref().context("`run` checked for a cal split")?;
        Ok((items, sha))
    }

    pub fn record(&self, run_id: &str) -> Result<LedgerRecord> {
        ledger::read(&self.plan.ledger)?
            .into_iter()
            .find(|r| r.run_id == run_id)
            .with_context(|| format!("No run {run_id} in {}", self.plan.ledger.display()))
    }
}

/// In a run's `config`: what its answers depend on besides the model's `-c` spec.
pub(super) const SETTINGS: &str = "scored_with";
/// In a run's `config`: why its model would be refused without `--allow-leakage`, by split.
pub(super) const LEAKS: &str = "leakage_overridden";

/// Keep why a model would be refused for `rows` in `leaks`, and say it.
fn note_leaks(leaks: &mut Map<String, Value>, rows: &Rows, why: impl IntoIterator<Item = String>) {
    let why: Vec<String> = why.into_iter().collect();
    for w in &why {
        crate::ui::warn(&format!("LEAKAGE OVERRIDDEN: {w}"));
    }
    if !why.is_empty() {
        leaks.insert(rows.name.into(), json!(why));
    }
}

/// The models that `spec`, which `file` names, runs, and the ensemble that pools them, if it is one.
fn models(spec: &str, file: &Path) -> Result<(Vec<ModelSpec>, Option<ConsensusEngine>)> {
    let spec = strip_mock(spec);
    if !is_ensemble_file(spec) {
        return Ok((vec![ModelSpec::resolve_in_file(spec, file)?], None));
    }
    let ensemble = ConsensusEngine::load(Path::new(spec))?;
    Ok((ensemble.members().to_vec(), Some(ensemble)))
}

/// In a fingerprint, in place of the SHA-256 of base weights that are not on this machine.
const ABSENT: &str = "<no weights>";

/// What tells the model that `spec` names now from another one that was, or will be, at its path.
fn fingerprint(spec: &str, file: &Path) -> Result<String> {
    let (models, ensemble) = models(spec, file)?;
    let model_uses_native = |m: &ModelSpec| -> bool {
        if m.remote.is_some() {
            return true;
        }
        match (m.family, &m.model_dir) {
            (Checkpoint::AutoRoute, None) => {
                native::uses_native(Checkpoint::English, &Checkpoint::English.local_dir())
                    && native::uses_native(
                        Checkpoint::Multilingual,
                        &Checkpoint::Multilingual.local_dir(),
                    )
            }
            _ => native::uses_native(m.family, &m.base_weights_dir()),
        }
    };
    let simulated =
        native::backend() == native::Backend::Mock || models.iter().any(|m| !model_uses_native(m));
    let pooled = ensemble.iter().map(|e| format!("{:?}", e.weights()));
    let mut parts: Vec<String> = pooled.collect();
    for m in models {
        // The newer id also changes when a download records the weights that were there before.
        parts.push(m.display_model_id_v016());
        let bases = match (m.family, &m.model_dir) {
            (Checkpoint::AutoRoute, None) => vec![
                Checkpoint::English.local_dir(),
                Checkpoint::Multilingual.local_dir(),
            ],
            _ => vec![m.base_weights_dir()],
        };
        let sha = |dir: PathBuf| weights_sha256(&dir).unwrap_or_else(|| ABSENT.into());
        parts.extend(bases.into_iter().map(sha));
    }
    let joined = parts.join(" ");
    if simulated {
        Ok(format!("mock:{joined}"))
    } else {
        Ok(joined)
    }
}

/// Locate the saved `probe_bundle.json` for a `probe` ledger record.
fn probe_bundle_path(r: &LedgerRecord, ledger: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(p) = r.config["probe_bundle"].as_str().filter(|s| !s.is_empty()) {
        candidates.push(PathBuf::from(p));
    }
    if let Some(art) = &r.artifact_dir {
        candidates.push(art.join("probe_bundle.json"));
        candidates.push(art.clone());
    }
    if let Some(dir) = ledger.parent().filter(|p| !p.as_os_str().is_empty()) {
        candidates.push(dir.join("climb").join(&r.run_id).join("probe_bundle.json"));
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// Whether `r` scores a fitted probe bundle (either a `"probe"` run or a `"climb_confirm"`
/// confirmation of one).
fn is_probe_record(r: &LedgerRecord) -> bool {
    r.kind == "probe" || r.config["probe_bundle"].is_string()
}

/// Fingerprint of a ledger record's model (and probe bundle, for probe runs and their
/// confirmations).
fn fingerprint_record(r: &LedgerRecord, ledger: &Path) -> Result<String> {
    if is_probe_record(r) {
        let m = ModelSpec::locate(strip_mock(&r.model_spec), None)?;
        let sha = weights_sha256(&m.base_weights_dir()).unwrap_or_else(|| ABSENT.into());
        let bundle_sha = probe_bundle_path(r, ledger)
            .and_then(|p| file_sha256_hex(&p).ok())
            .unwrap_or_else(|| ABSENT.into());
        let simulated = native::backend() == native::Backend::Mock
            || !native::uses_native(m.family, &m.base_weights_dir());
        let prefix = if simulated { "mock:" } else { "" };
        return Ok(format!(
            "{prefix}probe {} {} {}",
            m.display_model_id_v016(),
            sha,
            bundle_sha
        ));
    }
    fingerprint(&r.model_spec, ledger)
}

/// The fingerprint of the model at the path of `r` in `ledger`, when it is not the one that `r`
/// scored. `None` too when that is not known: an older lemmata kept no fingerprint, or the model is
/// gone, or the weights under it, as in a copy of this directory on another machine.
pub(super) fn changed(r: &LedgerRecord, ledger: &Path) -> Option<String> {
    let then = r.config[SETTINGS]["model"].as_str()?;
    let now = fingerprint_record(r, ledger).ok()?;
    let is_gone = now.contains(ABSENT) && !then.contains(ABSENT);
    (now != then && !is_gone).then_some(now)
}

/// Whether the stock model of `r` was asked for sets, not for one label.
fn asked_for_sets(r: &LedgerRecord) -> bool {
    r.config[SETTINGS]["label_sets"] == json!(true)
}

/// The `--max-len` that `r` was scored with, if any. `None` when an older lemmata scored it.
pub(super) fn max_len_of(r: &LedgerRecord) -> Option<Option<usize>> {
    let max_len = r.config.get(SETTINGS)?["max_len"].as_u64();
    Some(max_len.map(|n| n as usize))
}

pub(super) fn show_max_len(n: Option<usize>) -> String {
    n.map_or("no --max-len".into(), |n| format!("--max-len {n}"))
}

/// Puts `--max-len` back when it is dropped.
pub(super) struct MaxLen(Option<usize>);

impl Drop for MaxLen {
    fn drop(&mut self) {
        native::release_models();
        native::set_max_len(self.0);
    }
}

/// Make models read what the one of `r` read, while the result lives: windows of the `--max-len`
/// that it was scored with. Refuses when this command rewrites the items in another way.
pub(super) fn as_scored(r: &LedgerRecord) -> Result<Option<MaxLen>> {
    let Some(then) = max_len_of(r) else {
        return Ok(None);
    };
    let (was, is) = (&r.config[SETTINGS]["transform"], item_transform().record());
    ensure!(
        *was == json!(is),
        "{} was scored on items rewritten with {was}, and this command rewrites them with {}. Pass the same --trajectory-format, --max-tool-chars, and --preprocessor",
        r.run_id,
        json!(is)
    );
    let now = native::max_len_override();
    if then == now {
        return Ok(None);
    }
    eprintln!(
        "  {} was scored with {}, so it runs with that here, not with {}",
        r.run_id,
        show_max_len(then),
        show_max_len(now)
    );
    // A loaded model keeps the length that it was loaded with.
    native::release_models();
    native::set_max_len(then);
    Ok(Some(MaxLen(now)))
}

/// `climb diff`: two runs on val, paired.
#[derive(Debug, Serialize)]
pub struct ClimbDiff {
    pub diff: PairedExperimentReport,
    /// Items that the second run gets right and the first did not.
    pub newly_fixed: Vec<RegressionCase>,
    /// The second run's wrong answers, the most confident first.
    pub confident_errors: Vec<ConfidentError>,
}

/// A wrong answer, and how sure of it the model was.
#[derive(Debug, Serialize)]
pub struct ConfidentError {
    pub item_id: String,
    pub question_id: String,
    pub predicted: Value,
    pub gold: Value,
    pub confidence: f64,
}

/// Take `fraction` of val's leakage groups out of the rows that rank candidates: whole groups,
/// and always the same ones. Returns the files of both parts, val first.
fn hold_out(
    plan: &ClimbPlan,
    questions: &Questions,
    val: &Path,
    fraction: f64,
) -> Result<[PathBuf; 2]> {
    // As the file has them. The manifest below names the rewrite that they hold, if any.
    let held_rewrite = held_rewrite(val)?;
    let items = FileSource::new(val).read_items_for(questions)?;
    let groups: Vec<String> = items
        .iter()
        .enumerate()
        .map(|(row, i)| cluster_key(i, row))
        .collect();
    let mut order: Vec<&String> = groups.iter().collect::<BTreeSet<_>>().into_iter().collect();
    order.sort_by_cached_key(|g| sha256_hex(g.as_bytes()));
    let n = (order.len() as f64 * fraction).round() as usize;
    ensure!(
        0 < n && n < order.len(),
        "confirm_fraction {fraction} of the {} groups of items in {} holds out {n}. Set another share, or leave confirm_fraction out",
        order.len(),
        val.display()
    );
    let held_out: BTreeSet<&String> = order[..n].iter().copied().collect();
    let id = sha256_hex(format!("{} {fraction}", file_sha256_hex(val)?).as_bytes());
    let dir = climb_dir(plan).join("splits").join(&id[..12]);
    let mut manifest = json!({"preprocessor": held_rewrite, "splits": {}});
    let mut write = |name: &str, held: bool| -> Result<PathBuf> {
        let mut text = String::new();
        for (item, group) in items.iter().zip(&groups) {
            if held_out.contains(group) == held {
                text += &serde_json::to_string(item)?;
                text.push('\n');
            }
        }
        let file = format!("{name}.jsonl");
        manifest["splits"][name] = json!({"file": file, "sha256": sha256_hex(text.as_bytes())});
        let path = dir.join(file);
        write_whole(&path, &text)?;
        Ok(path)
    };
    let files = [write("val", false)?, write("val_confirm", true)?];
    write_whole(&dir.join("dataset_manifest.json"), &manifest.to_string())?;
    Ok(files)
}

/// Write `text` to `path` through a temporary file, so that no reader finds half of it.
fn write_whole(path: &Path, text: &str) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path).with_context(|| format!("Cannot write {}", path.display()))
}

/// Refuse an objective or a constraint that no run can have a value for. It would show only once
/// the first model is trained and scored.
pub(super) fn check_metrics(
    plan: &ClimbPlan,
    questions: &Questions,
    val: &[DataItem],
) -> Result<()> {
    let has_label = |i: &DataItem| {
        let gold = i.ground_truth.as_ref();
        gold.is_some_and(|g| questions.keys().any(|q| g.contains_key(q)))
    };
    ensure!(
        val.iter().any(has_label),
        "No row of the val split has a label (`ground_truth`) for a question of the schema, so no run would have a score"
    );
    let has = |t: QuestionType| questions.values().any(|q| q.qtype == t);
    let label_sets = || {
        let mut settings = plan.stages.iter().flat_map(|s| &s.candidates);
        has_label_sets(val, questions, SETS_FOR_FINETUNE)
            || settings.any(|c| {
                let finetune = c.finetune.as_ref();
                finetune.is_some_and(|f| f.get("multi_label") == Some(&json!(true)))
            })
    };
    let constraints = plan.constraints.iter().map(Constraint::metric);
    for metric in std::iter::once(plan.objective).chain(constraints) {
        let needs = match metric {
            Metric::PrAuc | Metric::RocAuc if !has(QuestionType::Noul) => "a `noul` question",
            Metric::ScoreMae if !has(QuestionType::Score) => "a `score` question",
            Metric::MicroF1 if !label_sets() => "multi-label answers",
            _ => continue,
        };
        bail!("The plan uses {metric}, which needs {needs}. Its schema and val split have none");
    }
    Ok(())
}

/// Refuse to set answers to `a` against answers to `b` when they decide other things: a question,
/// its type, or its labels differ. Another wording of the same decision is fine.
pub(super) fn same_decisions(a: &Questions, b: &Questions) -> Result<()> {
    let decision = |questions: &Questions, qid: &String| {
        questions.get(qid).map(|q| {
            let labels = QuestionJudge::new(qid, q, &BTreeMap::new())
                .labels()
                .to_vec();
            (q.qtype, labels.into_iter().collect::<BTreeSet<_>>())
        })
    };
    for qid in a.keys().chain(b.keys()) {
        ensure!(
            decision(a, qid) == decision(b, qid),
            "their schemas differ in question `{qid}`: only one has it, or its type or labels are not the same"
        );
    }
    Ok(())
}

/// Refuse the schema `other` of a candidate, unless it asks the plan's `questions` in other words.
/// The options keep their order, because a paired test reads logits by position.
fn check_wording(questions: &Questions, other: &Questions) -> Result<()> {
    for qid in questions.keys().chain(other.keys()) {
        let decision = |q: &Questions| q.get(qid).map(|q| (q.qtype, probe_labels(q)));
        ensure!(
            decision(questions) == decision(other),
            "`{qid}` must have the type and the options that it has in the plan's own `schema`, in the same order. Only the words around them may differ"
        );
    }
    ensure!(
        compute_schema_hash(questions) != compute_schema_hash(other),
        "it words nothing in another way than the plan's own `schema`, which each candidate answers too. Leave it out"
    );
    Ok(())
}

/// A classifier configuration that leaves the probabilities of [`as_served`] as they are.
fn served_config(answers: &Predictions) -> ClassifierConfig {
    let mut config = ClassifierConfig::with_checkpoint(Checkpoint::English);
    config.temperature_by_options = ["choice", "score", "noul"]
        .iter()
        .flat_map(|t| ["2", "3-5", "6-10", "11+"].map(|k| (format!("{t}:{k}"), 1.0)))
        .collect();
    let mut all = answers.rows.iter().flat_map(|r| r.answers.values());
    config.multi_label = all.any(|a| a.answer.selected_labels.is_some());
    config
}

/// The answers with logits that give back the probabilities the model served. `paired_eval` would
/// calibrate the raw logits again, and that needs the model.
fn as_served(answers: &Predictions, questions: &Questions) -> Vec<(String, DecisionResult)> {
    let judges: BTreeMap<&String, QuestionJudge> = questions
        .iter()
        .map(|(qid, q)| (qid, QuestionJudge::new(qid, q, &BTreeMap::new())))
        .collect();
    let mut results = answers.results();
    for (qid, a) in results.iter_mut().flat_map(|(_, r)| &mut r.answers) {
        // Without logits, the probabilities themselves count. A label of a set has its own.
        a.logits = a.selected_labels.is_some().then(|| {
            let logit = |label: &String| {
                let p = a.probabilities.get(label).copied().unwrap_or_default();
                let p = p.clamp(1e-6, 1.0 - 1e-6);
                (p / (1.0 - p)).ln()
            };
            judges[qid].labels().iter().map(logit).collect()
        });
    }
    results
}

/// The metric that a paired test compares for `objective`, its change, and its p-value.
// ponytail: `paired_eval` has no test for the AUCs of a `noul` question, slices, cost, or latency.
// Accuracy stands in for those, by name. Add them there when an objective needs one.
fn tested(s: &PairedComparisonSummary, objective: Metric) -> (Metric, &MetricDeltaCi, f64) {
    let own = match objective {
        Metric::MacroF1 => s.macro_f1.as_ref(),
        Metric::WeightedF1 => s.weighted_f1.as_ref(),
        Metric::MicroF1 => s.multi_label_f1.as_ref(),
        Metric::ScoreMae => s.score_mae.as_ref(),
        Metric::Nll => s.nll.as_ref(),
        Metric::Ece => s.ece.as_ref(),
        Metric::Aurc => Some(&s.aurc),
        _ => None,
    };
    if let Some(change) = own {
        return (objective, change, change.p_perm);
    }
    (Metric::Accuracy, &s.accuracy, s.accuracy_p())
}
