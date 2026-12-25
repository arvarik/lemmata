use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use crate::datasource::DataItem;
use crate::engine::classifier::{ClassifierConfig, LayaClassifier};
use crate::engine::eval::{InvalidLabel, QuestionJudge};
use crate::engine::metrics::{
    P_FLOOR, calculate_ece, label_warning, resolve_ground_truth_for_question,
};
use crate::model::{Checkpoint, ChunkStrategy, Question, QuestionType};

/// Lowest temperature lemmata fits or applies to a bucket.
pub const MIN_TEMPERATURE: f64 = 0.5;
/// Highest temperature lemmata fits or applies to a bucket.
pub const MAX_TEMPERATURE: f64 = 5.0;
/// Fewer labeled samples than this cannot support a fitted bucket temperature.
pub const DEFAULT_MIN_BUCKET_SAMPLES: usize = 30;

/// Loss function minimized during temperature calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CalibrationLoss {
    /// Negative Log-Likelihood (Cross-Entropy Loss)
    Nll,
    /// Strictly Proper Mean Squared Error of Probabilities
    Brier,
    /// Expected Calibration Error across confidence bins. Scores and label sets have none, and are
    /// fitted on their NLL.
    Ece,
}

impl std::str::FromStr for CalibrationLoss {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().trim() {
            "nll" | "cross_entropy" | "log_loss" => Ok(Self::Nll),
            "brier" | "mse" => Ok(Self::Brier),
            "ece" => Ok(Self::Ece),
            other => bail!(
                "Unknown loss function '{}'. Supported: nll, brier, ece",
                other
            ),
        }
    }
}

/// A single validation instance used for temperature optimization.
#[derive(Debug, Clone)]
pub struct ValidationSample {
    pub raw_logits: Vec<f64>,
    pub target_index: usize,
    pub option_weights: Vec<f64>,
}

/// The labelled answers that share one temperature.
struct Bucket {
    qtype: QuestionType,
    /// The answers are sets of labels. Each label is a sample then, and else each answer.
    is_set: bool,
    answers: usize,
    samples: Vec<ValidationSample>,
}

/// Parse cost weights from "label=weight,label2=weight2" or a JSON file path.
pub fn parse_cost_weights(spec: &str) -> Result<BTreeMap<String, f64>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Ok(BTreeMap::new());
    }
    let entry = |k: &str, w: f64| {
        let k = k.trim();
        if !(w > 0.0 && w.is_finite()) {
            bail!("Cost weight for '{k}' must be a positive number (got {w})");
        }
        Ok((k.to_lowercase(), w))
    };
    let path = Path::new(trimmed);
    if path.exists() {
        let content = std::fs::read_to_string(path)?;
        let raw: BTreeMap<String, f64> = serde_json::from_str(&content)?;
        return raw.iter().map(|(k, w)| entry(k, *w)).collect();
    }
    let mut map = BTreeMap::new();
    for part in trimmed.split(',') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        let Some((k, v_str)) = part.split_once('=').or_else(|| part.split_once(':')) else {
            bail!(
                "Invalid cost weight entry '{}'. Expected format: label=weight",
                part
            );
        };
        let w: f64 = v_str
            .trim()
            .parse()
            .map_err(|_| anyhow::anyhow!("Invalid numeric cost weight in '{}'", part))?;
        map.extend([entry(k, w)?]);
    }
    Ok(map)
}

/// Detailed calibration outcome for a single question bucket (e.g. choice:3-5). Its metrics are
/// those of `eval` ([`Judged`](crate::engine::Judged)).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BucketCalibrationReport {
    pub bucket: String,
    /// Labelled answers.
    pub sample_count: usize,
    pub raw_temperature: f64,
    /// `None` for scores and label sets: they have no one confidence.
    pub raw_ece: Option<f64>,
    pub raw_nll: f64,
    pub raw_brier: f64,
    pub optimal_temperature: f64,
    pub calibrated_ece: Option<f64>,
    pub calibrated_nll: f64,
    pub calibrated_brier: f64,
    pub ece_improvement_pct: Option<f64>,
    pub iterations: usize,
}

/// Per-question calibration summary row.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QuestionCalibrationSummary {
    pub question_id: String,
    pub bucket_key: String,
    pub optimal_temperature: f64,
    /// The ECE of the question's bucket. `None` when that has none.
    pub ece_before: Option<f64>,
    pub ece_after: Option<f64>,
}

/// Overall calibration run report across all buckets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationReport {
    pub dataset_name: String,
    pub total_samples: usize,
    pub loss_function: CalibrationLoss,
    pub buckets: Vec<BucketCalibrationReport>,
    /// Over the answers of the buckets with an ECE. `None` without any.
    pub average_raw_ece: Option<f64>,
    pub average_calibrated_ece: Option<f64>,
    pub overall_improvement_pct: Option<f64>,
    pub tuning_duration_ms: f64,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cost_weights: BTreeMap<String, f64>,
    #[serde(default)]
    pub raw_expected_cost: f64,
    #[serde(default)]
    pub calibrated_expected_cost: f64,
    #[serde(default)]
    pub cost_reduction_pct: f64,
    #[serde(default)]
    pub uncalibrated_ece: Option<f64>,
    #[serde(default)]
    pub calibrated_ece: Option<f64>,
    #[serde(default)]
    pub ece_reduction_pct: Option<f64>,
    #[serde(default)]
    pub uncalibrated_brier: f64,
    #[serde(default)]
    pub calibrated_brier: f64,
    #[serde(default)]
    pub global_temperature: f64,
    #[serde(default)]
    pub per_question: Vec<QuestionCalibrationSummary>,
}

/// Calibration metadata serialized into rl_agent_config.json.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationMetadata {
    pub dataset: String,
    pub samples_evaluated: usize,
    /// `None` when only scores and label sets were fitted. They have no ECE.
    pub raw_mean_ece: Option<f64>,
    pub calibrated_mean_ece: Option<f64>,
    pub improvement_pct: Option<f64>,
    pub calibrated_at: String,
}

/// Calibrated configuration structure matching rl_agent_config.json.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibratedAgentConfig {
    pub checkpoint: String,
    pub temperature: f64,
    pub temperature_by_options: BTreeMap<String, f64>,
    pub loss_function: String,
    pub metadata: CalibrationMetadata,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub cost_weights: BTreeMap<String, f64>,
}

/// Automated temperature tuner optimizing per-bucket calibration parameters.
pub struct CalibrationTuner {
    checkpoint: Checkpoint,
    model_spec: crate::model::ModelSpec,
    loss: CalibrationLoss,
    bins: usize,
    cost_weights: BTreeMap<String, f64>,
    min_bucket_samples: usize,
    label_sets: bool,
    chunk_strategy: Option<ChunkStrategy>,
}

impl CalibrationTuner {
    pub fn new(checkpoint: Checkpoint) -> Self {
        Self::with_model_spec(&crate::model::ModelSpec::from_checkpoint(checkpoint))
    }

    pub fn with_model_spec(spec: &crate::model::ModelSpec) -> Self {
        Self {
            checkpoint: spec.family,
            model_spec: spec.clone(),
            loss: CalibrationLoss::Nll,
            bins: 10,
            cost_weights: BTreeMap::new(),
            min_bucket_samples: DEFAULT_MIN_BUCKET_SAMPLES,
            label_sets: false,
            chunk_strategy: None,
        }
    }

    /// Override how long texts are cut or windowed while collecting calibration logits.
    pub fn with_chunk_strategy(mut self, strategy: ChunkStrategy) -> Self {
        self.chunk_strategy = Some(strategy);
        self
    }

    /// Fit a stock model for sets of labels, as `--multi-label` asks it. One that was trained on
    /// sets is fitted for them anyway.
    pub fn with_label_sets(mut self, sets: bool) -> Self {
        self.label_sets = sets;
        self
    }

    /// Buckets with fewer labeled samples keep their prior temperature.
    pub fn with_min_bucket_samples(mut self, n: usize) -> Self {
        self.min_bucket_samples = n.max(2);
        self
    }

    pub fn with_loss(mut self, loss: CalibrationLoss) -> Self {
        self.loss = loss;
        self
    }

    pub fn with_bins(mut self, bins: usize) -> Self {
        self.bins = bins.max(2);
        self
    }

    pub fn with_cost_weights(mut self, weights: BTreeMap<String, f64>) -> Self {
        self.cost_weights = weights
            .into_iter()
            .map(|(k, v)| (k.to_lowercase(), v.max(0.01)))
            .collect();
        self
    }

    /// Fit domain-specific calibration temperatures from labeled validation data.
    pub fn fit(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        dataset_name: &str,
    ) -> Result<(CalibrationReport, CalibratedAgentConfig)> {
        let (report, config, _) = self.fit_full(items, questions, dataset_name, false)?;
        Ok((report, config))
    }

    /// Single-pass temperature calibration that optionally also fits per-label log-biases
    /// from the exact same collected option logits without a second forward pass.
    pub fn fit_full(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        dataset_name: &str,
        include_label_bias: bool,
    ) -> Result<(
        CalibrationReport,
        CalibratedAgentConfig,
        Option<LabelBiasFit>,
    )> {
        if items.is_empty() {
            bail!("Validation dataset cannot be empty for calibration");
        }
        if questions.is_empty() {
            bail!("Questions schema cannot be empty for calibration");
        }

        let start_time = Instant::now();
        let mut config = ClassifierConfig::with_model_spec(&self.model_spec);
        if let Some(strategy) = self.chunk_strategy {
            config.chunk_strategy = strategy;
        }
        if let Some(remote) = &config.remote
            && config.chunk_strategy != ChunkStrategy::default()
        {
            bail!(
                "{remote} is on a server, which words and cuts the input itself, so --hypothesis-template and --chunk-strategy cannot apply to it. Leave them out."
            );
        }
        config.multi_label |= self.label_sets;
        let classifier = LayaClassifier::new(config);

        let is_set =
            |q: &Question| classifier.config().multi_label && q.qtype == QuestionType::Choice;
        let judges: BTreeMap<&str, QuestionJudge> = questions
            .iter()
            .map(|(qid, q)| (qid.as_str(), QuestionJudge::new(qid, q, &BTreeMap::new())))
            .collect();

        // The gold labels of each item, by question. One distribution over the labels gives a set
        // of them no probability.
        let mut labelled = Vec::new();
        let (mut invalid, mut sets) = (Vec::new(), 0);
        for item in items {
            let mut labels = Vec::new();
            for (qid, q) in questions {
                let gt = item.ground_truth.as_ref();
                let value = resolve_ground_truth_for_question(gt, qid, q, questions.len());
                match judges[qid.as_str()].gold(value) {
                    Ok(None) => {}
                    Ok(Some(gold)) if is_set(q) || gold.labels.len() == 1 => {
                        labels.push((qid.as_str(), gold.labels));
                    }
                    Ok(Some(_)) => sets += 1,
                    Err(reason) => invalid.push(InvalidLabel {
                        item_id: item.id.clone(),
                        question_id: qid.clone(),
                        reason,
                    }),
                }
            }
            if !labels.is_empty() {
                labelled.push((item, labels));
            }
        }
        if let Some(warning) = label_warning(&invalid) {
            crate::ui::warn(&warning);
        }
        if sets > 0 {
            crate::ui::warn(&format!(
                "{sets} gold labels are sets of labels. This model gives one label, so the fit leaves them out."
            ));
        }
        if labelled.is_empty() {
            bail!(
                "No labeled ground-truth targets found in dataset. Ensure items specify 'ground_truth' fields."
            );
        }

        let asked: Vec<(&DataItem, Vec<&str>)> = labelled
            .iter()
            .map(|(item, labels)| (*item, labels.iter().map(|(qid, _)| *qid).collect()))
            .collect();
        let logits = classifier.compute_logits(&asked, questions)?;

        let weight = |key: &str| self.cost_weights.get(&key.to_lowercase()).copied();
        let bucket_of =
            |q: &Question, k: usize| classifier.get_temperature_bucket(q.qtype, k.max(2));
        let mut buckets: BTreeMap<String, Bucket> = BTreeMap::new();
        let mut bias_inputs: BTreeMap<&str, Vec<(Vec<f64>, usize)>> = BTreeMap::new();
        let answers = labelled.iter().zip(logits);
        for ((qid, gold), logits) in answers.flat_map(|((_, l), z)| l.iter().zip(z)) {
            let q = &questions[*qid];
            let bucket = buckets
                .entry(bucket_of(q, logits.len()))
                .or_insert_with(|| Bucket {
                    qtype: q.qtype,
                    is_set: is_set(q),
                    answers: 0,
                    samples: Vec::new(),
                });
            bucket.answers += 1;
            let mut add = |raw_logits, target_index, option_weights| {
                bucket.samples.push(ValidationSample {
                    raw_logits,
                    target_index,
                    option_weights,
                })
            };
            match q.qtype {
                // Each label has its own probability, sigmoid(z / T). That is softmax([0, z] / T)[1].
                // train.py fits the temperature of a multi-label model in the same way.
                QuestionType::Choice if is_set(q) => {
                    for (i, z) in logits.into_iter().enumerate() {
                        add(vec![0.0, z], usize::from(gold.contains(&i)), vec![1.0; 2]);
                    }
                }
                QuestionType::Choice => {
                    if include_label_bias {
                        let of_question = bias_inputs.entry(*qid).or_default();
                        of_question.push((logits.clone(), gold[0]));
                    }
                    let labels = judges[qid].labels().iter();
                    add(
                        logits,
                        gold[0],
                        labels.map(|l| weight(l).unwrap_or(1.0)).collect(),
                    );
                }
                QuestionType::Score => {
                    let weights = vec![1.0; logits.len()];
                    add(logits, gold[0], weights);
                }
                // `true` comes first, because it wins a tie.
                QuestionType::Noul => {
                    let yes = weight("true").or_else(|| weight(qid)).unwrap_or(1.0);
                    let no = weight("false").unwrap_or(1.0);
                    let logits = logits.into_iter().rev().collect();
                    add(logits, 1 - gold[0], vec![yes, no]);
                }
            }
        }
        let total_samples: usize = buckets.values().map(|b| b.answers).sum();

        let default_qtype_temps = if self.model_spec.is_custom_or_adapted() {
            [1.0, 1.0, 1.0]
        } else {
            self.checkpoint.default_temperatures()
        };
        let default_bucket_temps = if self.model_spec.is_custom_or_adapted() {
            std::collections::HashMap::new()
        } else {
            self.checkpoint.default_temperature_by_options()
        };
        let std_buckets = [
            ("choice:2", 0usize),
            ("choice:3-5", 0),
            ("choice:6-10", 0),
            ("choice:11+", 0),
            ("score:2", 1),
            ("score:3-5", 1),
            ("score:6-10", 1),
            ("score:11+", 1),
            ("noul:2", 2),
            ("noul:3-5", 2),
            ("noul:6-10", 2),
            ("noul:11+", 2),
        ];
        let baseline_temps: BTreeMap<String, f64> = std_buckets
            .into_iter()
            .map(|(k, q_idx)| {
                let raw = default_bucket_temps
                    .get(k)
                    .copied()
                    .unwrap_or(default_qtype_temps[q_idx])
                    .clamp(MIN_TEMPERATURE, MAX_TEMPERATURE);
                (k.to_string(), (raw * 1000.0).round() / 1000.0)
            })
            .collect();

        let mut bucket_reports = Vec::new();
        let mut fitted_temperatures = BTreeMap::new();
        let mut raw_cost_sum = 0.0;
        let mut cal_cost_sum = 0.0;

        for (bucket_name, bucket) in &buckets {
            let samples = &bucket.samples;
            let prior_t = baseline_temps.get(bucket_name).copied().unwrap_or(1.0);
            let (raw_ece, raw_nll, raw_brier) = bucket.metrics(prior_t, self.bins);
            let loss = match self.loss {
                CalibrationLoss::Ece if raw_ece.is_none() => CalibrationLoss::Nll,
                loss => loss,
            };

            let (optimal_t, iterations) = if bucket.answers >= self.min_bucket_samples {
                // Evaluate a log-spaced grid over the safe range to handle non-smooth ECE step plateaus
                let grid_n = 40usize;
                let ln_min = MIN_TEMPERATURE.ln();
                let ln_max = MAX_TEMPERATURE.ln();
                let mut grid: Vec<f64> = (0..grid_n)
                    .map(|i| (ln_min + (ln_max - ln_min) * (i as f64 / (grid_n - 1) as f64)).exp())
                    .collect();
                grid.push(1.0);
                grid.push(prior_t);
                grid.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

                let mut best_grid_idx = 0;
                let mut best_grid_loss = f64::INFINITY;
                for (i, &t) in grid.iter().enumerate() {
                    let l = compute_bucket_loss(samples, t, loss, self.bins);
                    if l < best_grid_loss {
                        best_grid_loss = l;
                        best_grid_idx = i;
                    }
                }
                let lo = grid[best_grid_idx.saturating_sub(1)];
                let hi = grid[(best_grid_idx + 1).min(grid.len() - 1)];
                let (gss_t, _, iters) = golden_section_search(
                    |t| compute_bucket_loss(samples, t, loss, self.bins),
                    lo,
                    hi,
                    1e-4,
                    30,
                );
                let (full_gss_t, _, _) = golden_section_search(
                    |t| compute_bucket_loss(samples, t, loss, self.bins),
                    MIN_TEMPERATURE,
                    MAX_TEMPERATURE,
                    1e-4,
                    30,
                );
                grid.push(gss_t);
                grid.push(full_gss_t);

                // The lowest loss that does not make the ECE worse, where there is one
                let mut best_t = prior_t;
                let mut best_tuple = (
                    compute_bucket_loss(samples, prior_t, loss, self.bins),
                    raw_ece,
                );
                for cand in grid {
                    let t_round = (cand * 1000.0).round() / 1000.0;
                    let c_ece = bucket.metrics(t_round, self.bins).0;
                    if c_ece.zip(raw_ece).is_none_or(|(c, raw)| c <= raw + 1e-9) {
                        let c_loss = compute_bucket_loss(samples, t_round, loss, self.bins);
                        if c_loss < best_tuple.0 - 1e-9
                            || ((c_loss - best_tuple.0).abs() <= 1e-9 && c_ece < best_tuple.1)
                        {
                            best_tuple = (c_loss, c_ece);
                            best_t = t_round;
                        }
                    }
                }
                (best_t, iters)
            } else {
                crate::ui::warn(&format!(
                    "Bucket {bucket_name} has {} labeled samples (minimum {}). It keeps its prior temperature.",
                    bucket.answers, self.min_bucket_samples
                ));
                (prior_t, 0)
            };

            let (cal_ece, cal_nll, cal_brier) = bucket.metrics(optimal_t, self.bins);
            raw_cost_sum += compute_expected_asymmetric_cost(samples, prior_t, false);
            cal_cost_sum += compute_expected_asymmetric_cost(samples, optimal_t, true);

            fitted_temperatures.insert(bucket_name.clone(), optimal_t);
            bucket_reports.push(BucketCalibrationReport {
                bucket: bucket_name.clone(),
                sample_count: bucket.answers,
                raw_temperature: prior_t,
                raw_ece,
                raw_nll,
                raw_brier,
                optimal_temperature: optimal_t,
                calibrated_ece: cal_ece,
                calibrated_nll: cal_nll,
                calibrated_brier: cal_brier,
                ece_improvement_pct: improvement_pct(raw_ece, cal_ece),
                iterations,
            });
        }

        for (std_b, &def_t) in &baseline_temps {
            fitted_temperatures.entry(std_b.clone()).or_insert(def_t);
        }

        // Mean over the answers of the buckets that have the metric.
        let average = |metric: fn(&BucketCalibrationReport) -> Option<f64>| {
            let values = bucket_reports
                .iter()
                .filter_map(|b| Some((metric(b)?, b.sample_count as f64)));
            let (sum, n) = values.fold((0.0, 0.0), |(sum, n), (v, k)| (sum + v * k, n + k));
            (n > 0.0).then_some(sum / n)
        };
        let avg_raw_ece = average(|b| b.raw_ece);
        let avg_cal_ece = average(|b| b.calibrated_ece);
        let avg_raw_brier = average(|b| Some(b.raw_brier)).unwrap_or_default();
        let avg_cal_brier = average(|b| Some(b.calibrated_brier)).unwrap_or_default();
        let overall_improvement = improvement_pct(avg_raw_ece, avg_cal_ece);
        let tuning_duration_ms = start_time.elapsed().as_secs_f64() * 1000.0;
        let per_question: Vec<QuestionCalibrationSummary> = questions
            .iter()
            .map(|(qid, q)| {
                let bkey = bucket_of(q, judges[qid.as_str()].labels().len());
                let brep = bucket_reports.iter().find(|b| b.bucket == bkey);
                QuestionCalibrationSummary {
                    question_id: qid.clone(),
                    optimal_temperature: fitted_temperatures.get(&bkey).copied().unwrap_or(1.0),
                    ece_before: brep.and_then(|b| b.raw_ece),
                    ece_after: brep.and_then(|b| b.calibrated_ece),
                    bucket_key: bkey,
                }
            })
            .collect();

        let label_bias_fit = include_label_bias.then(|| {
            let mut fit = LabelBiasFit {
                weights: BTreeMap::new(),
                questions: BTreeMap::new(),
            };
            for (qid, samples) in bias_inputs {
                let labels = judges[qid].labels();
                let t = fitted_temperatures[&bucket_of(&questions[qid], labels.len())];
                // `classify` picks the best `p * weight`.
                let weights: Vec<f64> = labels
                    .iter()
                    .map(|l| weight(l).unwrap_or(1.0).ln())
                    .collect();
                let log_p = |logits: Vec<f64>| -> Vec<f64> {
                    let z = logits.iter().zip(&weights);
                    z.map(|(z, w)| z / t + w).collect()
                };
                let samples: Vec<(Vec<f64>, usize)> = samples
                    .into_iter()
                    .map(|(logits, target)| (log_p(logits), target))
                    .collect();
                record_label_bias_question(&mut fit, qid, labels, &samples);
            }
            fit
        });

        let n_samp = buckets.values().map(|b| b.samples.len()).sum::<usize>() as f64;
        let raw_expected_cost = ((raw_cost_sum / n_samp) * 10000.0).round() / 10000.0;
        let calibrated_expected_cost = ((cal_cost_sum / n_samp) * 10000.0).round() / 10000.0;
        let cost_reduction_pct = if raw_expected_cost > 1e-6 {
            (((raw_expected_cost - calibrated_expected_cost) / raw_expected_cost) * 10000.0).round()
                / 100.0
        } else {
            0.0
        };

        let report = CalibrationReport {
            dataset_name: dataset_name.to_string(),
            total_samples,
            loss_function: self.loss,
            buckets: bucket_reports,
            average_raw_ece: avg_raw_ece,
            average_calibrated_ece: avg_cal_ece,
            overall_improvement_pct: overall_improvement,
            tuning_duration_ms,
            cost_weights: self.cost_weights.clone(),
            raw_expected_cost,
            calibrated_expected_cost,
            cost_reduction_pct,
            uncalibrated_ece: avg_raw_ece,
            calibrated_ece: avg_cal_ece,
            ece_reduction_pct: overall_improvement,
            uncalibrated_brier: avg_raw_brier,
            calibrated_brier: avg_cal_brier,
            global_temperature: 1.0,
            per_question,
        };

        let config = CalibratedAgentConfig {
            checkpoint: classifier.config().recorded_model(),
            temperature: 1.0,
            temperature_by_options: fitted_temperatures,
            loss_function: format!("{:?}", self.loss).to_lowercase(),
            metadata: CalibrationMetadata {
                dataset: dataset_name.to_string(),
                samples_evaluated: total_samples,
                raw_mean_ece: avg_raw_ece,
                calibrated_mean_ece: avg_cal_ece,
                improvement_pct: overall_improvement,
                calibrated_at: crate::engine::metrics::format_utc_iso8601(),
            },
            cost_weights: self.cost_weights.clone(),
        };

        Ok((report, config, label_bias_fit))
    }

    /// Format calibration report as a frameless `<= 80`-column table.
    pub fn format_table(report: &CalibrationReport, export_path: Option<&Path>) -> String {
        use crate::ui::term::{self, ColorMode, Column, Report, Table, Verdict};

        let mut table = Table::new([
            Column::left("Bucket"),
            Column::right("Rows"),
            Column::right("Temp"),
            Column::right("Raw NLL"),
            Column::right("Cal NLL"),
            Column::right("Raw ECE"),
            Column::right("Cal ECE"),
        ]);
        for b in &report.buckets {
            table.row([
                b.bucket.clone(),
                term::fmt_count(b.sample_count as u64),
                format!("{:.3}", b.optimal_temperature),
                term::fmt_score(b.raw_nll),
                term::fmt_score(b.calibrated_nll),
                term::fmt_score_opt(b.raw_ece),
                term::fmt_score_opt(b.calibrated_ece),
            ]);
        }
        table.row([
            "Average".to_string(),
            term::fmt_count(report.total_samples as u64),
            term::DASH.into(),
            term::DASH.into(),
            term::DASH.into(),
            term::fmt_score_opt(report.average_raw_ece),
            term::fmt_score_opt(report.average_calibrated_ece),
        ]);

        let headline = match (report.average_raw_ece, report.average_calibrated_ece) {
            (Some(raw), Some(cal)) => format!(
                "Temperature calibration ({}): ECE {} -> {} ({} samples).",
                report.dataset_name,
                term::fmt_score(raw),
                term::fmt_score(cal),
                term::fmt_count(report.total_samples as u64)
            ),
            _ => format!(
                "Temperature calibration ({}): {} samples ({:?} loss).",
                report.dataset_name,
                term::fmt_count(report.total_samples as u64),
                report.loss_function
            ),
        };

        let mut rep = Report::status(Verdict::Pass, headline)
            .table(table)
            .note(format!(
                "Loss: {:?} ({}).",
                report.loss_function,
                term::fmt_ms(report.tuning_duration_ms)
            ));

        if !report.cost_weights.is_empty() {
            let weights_str: Vec<String> = report
                .cost_weights
                .iter()
                .map(|(k, v)| format!("{k}={v:.2}x"))
                .collect();
            rep = rep.note(format!(
                "Cost weights ({}): risk {} -> {} ({:+.1} %).",
                weights_str.join(", "),
                term::fmt_score(report.raw_expected_cost),
                term::fmt_score(report.calibrated_expected_cost),
                report.cost_reduction_pct
            ));
        }

        if let Some(path) = export_path {
            rep = rep.note(format!("Saved calibrated config to {}.", path.display()));
        }

        rep.render(ColorMode::for_stdout())
    }

    /// Format calibration report as JSON string.
    pub fn format_json(report: &CalibrationReport) -> Result<String> {
        Ok(serde_json::to_string_pretty(report)?)
    }
}

impl Bucket {
    /// (ECE, NLL, Brier) of the answers at temperature `t`, as `eval` measures them.
    fn metrics(&self, t: f64, bins: usize) -> (Option<f64>, f64, f64) {
        let (ece, _, brier) = compute_bucket_metrics(&self.samples, t, bins);
        let log_loss = |s: &ValidationSample| {
            let p = softmax(&s.raw_logits, t);
            -p[s.target_index].max(P_FLOOR).ln()
        };
        let nll = self.samples.iter().map(log_loss).sum::<f64>() / self.samples.len() as f64;
        // A yes/no answer and a label of a set are one probability. Both options have its error.
        let one_probability = self.is_set || self.qtype == QuestionType::Noul;
        (
            (!self.is_set && self.qtype != QuestionType::Score).then_some(ece),
            nll,
            if one_probability { brier / 2.0 } else { brier },
        )
    }
}

/// By how many percent the ECE fell. 0 when there was nothing to improve.
fn improvement_pct(raw: Option<f64>, calibrated: Option<f64>) -> Option<f64> {
    let (raw, calibrated) = (raw?, calibrated?);
    Some(if raw > 1e-6 {
        ((raw - calibrated) / raw) * 100.0
    } else {
        0.0
    })
}

/// Compute scalar loss for a bucket at temperature T.
fn compute_bucket_loss(
    samples: &[ValidationSample],
    t: f64,
    loss: CalibrationLoss,
    bins: usize,
) -> f64 {
    let (ece, nll, brier) = compute_bucket_metrics(samples, t, bins);
    match loss {
        CalibrationLoss::Nll => nll,
        CalibrationLoss::Brier => brier,
        CalibrationLoss::Ece => ece,
    }
}

/// The probabilities of the options with these logits at temperature `t`.
pub(crate) fn softmax(logits: &[f64], t: f64) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = logits
        .iter()
        .map(|z| ((z - max) / t.max(0.01)).exp())
        .collect();
    let sum: f64 = e.iter().sum();
    e.into_iter().map(|e| e / sum).collect()
}

/// The option with the best `p * weight`. The first one wins a tie.
fn best_option(probs: &[f64], weights: &[f64]) -> usize {
    let value = |i: usize| probs[i] * weights.get(i).copied().unwrap_or(1.0);
    (0..probs.len()).fold(0, |best, i| if value(i) > value(best) { i } else { best })
}

/// Compute expected asymmetric Bayes cost across samples at temperature T.
fn compute_expected_asymmetric_cost(
    samples: &[ValidationSample],
    t: f64,
    use_cost_rule: bool,
) -> f64 {
    let cost = |s: &ValidationSample| {
        let probs = softmax(&s.raw_logits, t);
        let best = best_option(
            &probs,
            if use_cost_rule {
                &s.option_weights
            } else {
                &[]
            },
        );
        // Expected conditional risk + realized asymmetric penalty
        let target_w = s.option_weights.get(s.target_index).copied().unwrap_or(1.0);
        let realized = f64::from(best != s.target_index) * target_w;
        0.5 * realized + 0.5 * target_w * (1.0 - probs[s.target_index])
    };
    samples.iter().map(cost).sum()
}

/// (ECE, NLL, Brier) of the samples at temperature `t`, for a fit. The cost weights choose the
/// answer that the ECE judges, and move no probability. The NLL has no floor like [`P_FLOOR`]: it
/// would make unlike temperatures equal, and a search needs their order. The Brier score sums over
/// the options.
pub(crate) fn compute_bucket_metrics(
    samples: &[ValidationSample],
    t: f64,
    bins: usize,
) -> (f64, f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let (mut confidence, mut correct) = (Vec::new(), Vec::new());
    let (mut nll, mut brier) = (0.0, 0.0);
    for s in samples {
        let probs = softmax(&s.raw_logits, t);
        let best = best_option(&probs, &s.option_weights);
        confidence.push(probs[best]);
        correct.push(best == s.target_index);
        nll -= probs[s.target_index].max(1e-12).ln();
        for (i, p) in probs.iter().enumerate() {
            brier += (p - f64::from(i == s.target_index)).powi(2);
        }
    }
    let n = samples.len() as f64;
    (
        calculate_ece(&confidence, &correct, bins),
        nll / n,
        brier / n,
    )
}

/// 1D Golden-Section Search minimization algorithm.
pub fn golden_section_search<F>(
    mut f: F,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iter: usize,
) -> (f64, f64, usize)
where
    F: FnMut(f64) -> f64,
{
    let phi = (5.0f64.sqrt() - 1.0) / 2.0;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    let mut iter = 0;

    while (b - a).abs() > tol && iter < max_iter {
        iter += 1;
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = f(d);
        }
    }

    let best_x = (a + b) / 2.0;
    let best_f = f(best_x);
    (best_x, best_f, iter)
}

/// One log-bias per choice label that maximizes the likelihood of the labelled answers (vector
/// scaling with a bias term, Guo et al. 2017), with L2 regularization. Zero-shot models favor some
/// label words regardless of the text, and the bias removes that prior. The result goes into
/// `cost_weights`, because `classify` picks `argmax p × w`, which is `p` shifted by `ln w`. Fit on
/// held-out labelled data, not on the data you will test on.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LabelBiasFit {
    /// `exp(bias)` per lowercase choice label, for `cost_weights`.
    pub weights: BTreeMap<String, f64>,
    /// Per choice question: (labelled samples, accuracy before, accuracy after) on the fit data.
    pub questions: BTreeMap<String, (usize, f64, f64)>,
}

/// L2 penalty on the label biases. It keeps labels with few or no examples near zero.
const LABEL_BIAS_L2: f64 = 0.01;

fn softmax_with_bias(log_p: &[f64], bias: &[f64]) -> Vec<f64> {
    let z: Vec<f64> = log_p.iter().zip(bias).map(|(a, b)| a + b).collect();
    softmax(&z, 1.0)
}

/// Gradient descent on the mean negative log-likelihood of `softmax(log_p + bias)`, plus L2.
/// The objective is convex in the bias. The result is centered, which softmax ignores.
fn fit_bias(samples: &[(Vec<f64>, usize)], k: usize) -> Vec<f64> {
    let n = samples.len().max(1) as f64;
    let mut bias = vec![0.0; k];
    for _ in 0..500 {
        let mut grad: Vec<f64> = bias.iter().map(|b| 2.0 * LABEL_BIAS_L2 * b).collect();
        for (log_p, target) in samples {
            for (j, q_j) in softmax_with_bias(log_p, &bias).into_iter().enumerate() {
                grad[j] += (q_j - f64::from(j == *target)) / n;
            }
        }
        for (b, g) in bias.iter_mut().zip(grad) {
            *b -= g;
        }
    }
    let mean = bias.iter().sum::<f64>() / k as f64;
    bias.iter().map(|b| b - mean).collect()
}

fn record_label_bias_question(
    fit: &mut LabelBiasFit,
    qid: &str,
    labels: &[String],
    samples: &[(Vec<f64>, usize)],
) {
    if samples.is_empty() || labels.is_empty() {
        return;
    }
    let k = labels.len();
    let n = samples.len() as f64;
    let bias = fit_bias(samples, k);
    let zero = vec![0.0; k];
    let accuracy = |b: &[f64]| {
        samples
            .iter()
            .filter(|(log_p, t)| best_option(&softmax_with_bias(log_p, b), &[]) == *t)
            .count() as f64
            / n
    };
    fit.questions.insert(
        qid.to_string(),
        (samples.len(), accuracy(&zero), accuracy(&bias)),
    );
    for (label, b) in labels.iter().zip(&bias) {
        let key = label.to_lowercase();
        if fit.weights.contains_key(&key) {
            crate::ui::warn(&format!(
                "Label '{label}' appears in more than one choice question. Its bias comes from the first one."
            ));
            continue;
        }
        fit.weights.insert(key, b.exp());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn label_bias_removes_a_constant_label_preference() {
        // The model always gives label 0 a +1.0 head start, so it wins even when label 1 is true.
        let samples: Vec<(Vec<f64>, usize)> = (0..40)
            .map(|i| {
                let target = i % 2;
                let mut log_p = vec![-2.0, -2.0];
                log_p[target] += 0.6;
                log_p[0] += 1.0;
                (log_p, target)
            })
            .collect();
        let before = samples
            .iter()
            .filter(|(lp, t)| best_option(lp, &[]) == *t)
            .count();
        let bias = fit_bias(&samples, 2);
        let after = samples
            .iter()
            .filter(|(lp, t)| best_option(&softmax_with_bias(lp, &bias), &[]) == *t)
            .count();
        assert_eq!(before, 20);
        assert_eq!(after, 40);
        assert!(bias[1] > bias[0]);
    }

    /// Before the fit, `calibrate` measures the answers as `eval` does: the same labels count, and
    /// the same metrics exist. The temperatures have 3 decimals here, and the answers of `eval` 4.
    #[test]
    fn the_metrics_before_the_fit_are_those_of_eval() {
        let names = |labels: [&str; 3]| labels.map(String::from).to_vec();
        let questions = BTreeMap::from([
            (
                "dept".to_string(),
                Question::new_choice("Which team?", names(["billing", "technical", "sales"])),
            ),
            ("refund".to_string(), Question::new_noul("A refund?")),
            (
                "urgency".to_string(),
                Question::new_score("How urgent?", names(["low", "normal", "critical"])),
            ),
        ]);
        let items: Vec<DataItem> = [
            (
                "Refund my billing charge",
                r#"{"dept": "billing", "refund": true, "urgency": 1}"#,
            ),
            (
                "A critical technical error",
                r#"{"dept": ["technical"], "refund": "no", "urgency": 2}"#,
            ),
            (
                "Pricing for sales",
                r#"{"dept": "Sales", "refund": 0, "urgency": "0"}"#,
            ),
            (
                "Billing error, urgent refund",
                r#"{"dept": "technical", "refund": true, "urgency": 1.5}"#,
            ),
            // Two labels, and three that the questions cannot read.
            ("Billing and sales", r#"{"dept": ["billing", "sales"]}"#),
            (
                "Hello",
                r#"{"dept": "legal", "refund": "maybe", "urgency": 3}"#,
            ),
        ]
        .into_iter()
        .map(|(text, labels)| {
            DataItem::new(text, serde_json::json!({ "text": text }), "test")
                .with_ground_truth(serde_json::from_str(labels).unwrap())
        })
        .collect();

        let tuner = CalibrationTuner::new(Checkpoint::English);
        let (report, _) = tuner.fit(&items, &questions, "test").unwrap();
        let classifier = LayaClassifier::with_checkpoint(Checkpoint::English);
        let eval = crate::engine::EvalEngine::new(&classifier, Default::default());
        let eval = eval.evaluate(&items, &questions).unwrap().report;
        assert_eq!(report.total_samples, 12);
        for (qid, key) in [
            ("dept", "choice:3-5"),
            ("refund", "noul:2"),
            ("urgency", "score:3-5"),
        ] {
            let bucket = report.buckets.iter().find(|b| b.bucket == key).unwrap();
            let want = &eval.questions[qid].metrics;
            let close = |a: Option<f64>, b: Option<f64>| match (a, b) {
                (Some(a), Some(b)) => (a - b).abs() < 2e-3,
                (a, b) => a == b,
            };
            assert_eq!(bucket.sample_count, 4, "{key}");
            assert!(
                close(bucket.raw_ece, want.ece),
                "{key}: {bucket:?} {want:?}"
            );
            assert!(
                close(Some(bucket.raw_brier), want.brier_score),
                "{key}: {bucket:?} {want:?}"
            );
            // `eval` leaves the set out of the NLL too, because the answer to it is one label.
            assert!(
                close(Some(bucket.raw_nll), want.nll),
                "{key}: {bucket:?} {want:?}"
            );
        }
    }

    #[test]
    fn a_bucket_counts_one_probability_once() {
        let bucket = |qtype, is_set, samples: &[([f64; 2], usize)]| Bucket {
            qtype,
            is_set,
            answers: samples.len(),
            samples: samples
                .iter()
                .map(|(logits, target)| ValidationSample {
                    raw_logits: logits.to_vec(),
                    target_index: *target,
                    option_weights: vec![1.0; 2],
                })
                .collect(),
        };
        // `true` at 0.5, which is right. As two options, its Brier score would be 0.5.
        let (ece, nll, brier) =
            bucket(QuestionType::Noul, false, &[([0.0, 0.0], 0)]).metrics(1.0, 10);
        assert_eq!((ece, brier), (Some(0.5), 0.25));
        assert!((nll - 2f64.ln()).abs() < 1e-12);
        // e^-40 is less than an answer can show, so it costs -ln(5e-5) = 9.9035.
        let wrong = [([40.0, 0.0], 1)];
        let (ece, nll, brier) = bucket(QuestionType::Score, false, &wrong).metrics(1.0, 10);
        assert_eq!(ece, None);
        assert!((nll - 9.9035).abs() < 1e-4 && (brier - 2.0).abs() < 1e-9);
        // The fit still sees that a higher temperature is better.
        let samples = bucket(QuestionType::Score, false, &wrong).samples;
        let loss = |t: f64| compute_bucket_loss(&samples, t, CalibrationLoss::Nll, 10);
        assert!((loss(1.5) - 40.0 / 1.5).abs() < 1e-9 && loss(1.0) > loss(1.5) + 0.9);
        // One label of a set, with the probability sigmoid(0) = 0.5.
        let (ece, _, brier) =
            bucket(QuestionType::Choice, true, &[([0.0, 0.0], 1)]).metrics(1.0, 10);
        assert_eq!((ece, brier), (None, 0.25));
    }

    #[test]
    fn test_golden_section_parabola_minimum() {
        let (min_x, min_y, iters) =
            golden_section_search(|x| (x - 2.5).powi(2) + 1.0, 0.0, 5.0, 1e-5, 30);
        assert!((min_x - 2.5).abs() < 1e-4);
        assert!((min_y - 1.0).abs() < 1e-4);
        assert!(iters > 5);
    }

    #[test]
    fn test_bucket_metrics_computation() {
        let sample = ValidationSample {
            raw_logits: vec![2.0, 0.5, -0.5],
            target_index: 0,
            option_weights: vec![1.0, 1.0, 1.0],
        };
        let (ece, nll, brier) = compute_bucket_metrics(&[sample], 1.0, 5);
        assert!(ece >= 0.0);
        assert!(nll > 0.0);
        assert!(brier >= 0.0);

        // Perfectly calibrated binary predictions ([0.60, 0.40] with 60% empirical accuracy)
        // must yield top-label ECE == 0.0 (not 0.40!).
        let logit_60 = (0.6_f64 / 0.4_f64).ln();
        let cal_samples: Vec<ValidationSample> = (0..10)
            .map(|i| ValidationSample {
                raw_logits: vec![logit_60, 0.0],
                target_index: if i < 6 { 0 } else { 1 },
                option_weights: vec![1.0, 1.0],
            })
            .collect();
        let (cal_ece, _, _) = compute_bucket_metrics(&cal_samples, 1.0, 10);
        assert!(
            cal_ece < 1e-9,
            "Perfectly calibrated 60% binary predictions should have ECE ~ 0.0, got {cal_ece}"
        );
    }

    #[test]
    fn test_parse_cost_weights_and_asymmetric_reduction() {
        let cw = parse_cost_weights("billing=5.0, security:10.0").unwrap();
        assert_eq!(cw.get("billing"), Some(&5.0));
        assert_eq!(cw.get("security"), Some(&10.0));

        // Sample where target is index 1 (raw logit slightly lower than index 0, but cost weight is 5x)
        let sample = ValidationSample {
            raw_logits: vec![1.0, 0.7],
            target_index: 1,
            option_weights: vec![1.0, 5.0],
        };
        let raw_cost = compute_expected_asymmetric_cost(std::slice::from_ref(&sample), 1.0, false);
        let cal_cost = compute_expected_asymmetric_cost(&[sample], 1.0, true);
        assert!(cal_cost < raw_cost);
    }
}
