//! Timed runs of a model, for `lemmata bench` and `lemmata report`.

use std::collections::{BTreeMap, HashSet};
use std::slice;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use serde::Serialize;

use crate::datasource::DataItem;
use crate::engine::LayaClassifier;
use crate::engine::eval::Section;
use crate::engine::stats::SpeedStats;
use crate::model::native;
use crate::model::{DecisionResult, Question};

/// How a timed run gives its items to the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum BenchMode {
    /// One item at a time: how long one request takes
    Sequential,
    /// All items at once, in batches of `--gpu-batch` on a GPU and in parallel on the CPU: how
    /// many items a second
    Batched,
}

/// What a timed run measured. Only the time inside the classifier counts.
#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkReport {
    pub mode: BenchMode,
    /// Items scored: the items of every iteration, and those of an included cold load.
    pub total_items: usize,
    /// Answers given: one for each item and question.
    pub total_questions: usize,
    /// Tokens that the model read, without padding. The mock estimates them.
    pub total_tokens: usize,
    pub throughput_items_per_sec: f64,
    pub throughput_questions_per_sec: f64,
    pub throughput_tokens_per_sec: f64,
    /// Time per item. In a batched run on a GPU, an item takes its share of its batch.
    pub speed: SpeedStats,
    /// Time of the first answer, with the load of the weights. `auto-best` loads several models
    /// for this, one for each route that the items take.
    pub cold_load_ms: f64,
    /// The answers of the last iteration.
    #[serde(skip)]
    pub answers: Vec<(String, DecisionResult)>,
}

impl BenchmarkReport {
    /// The report as a table for a terminal. A batched run shows no latency, because no item is
    /// answered in its share of a batch.
    pub fn to_table(&self) -> String {
        let ms = |v: f64| format!("{v:.2} ms");
        let speed = &self.speed;
        let mut rows = vec![
            (
                "Items per second",
                format!("{:.1}", self.throughput_items_per_sec),
            ),
            (
                "Answers per second",
                format!("{:.1}", self.throughput_questions_per_sec),
            ),
            (
                "Tokens per second",
                format!("{:.0}", self.throughput_tokens_per_sec),
            ),
        ];
        if self.mode == BenchMode::Sequential {
            rows.extend([
                ("Latency p50", ms(speed.latency_p50_ms)),
                ("Latency p90", ms(speed.latency_p90_ms)),
                ("Latency p95", ms(speed.latency_p95_ms)),
                ("Latency p99", ms(speed.latency_p99_ms)),
                ("Latency, mean", ms(speed.latency_avg_ms)),
                ("Latency, lowest", ms(speed.latency_min_ms)),
                ("Latency, highest", ms(speed.latency_max_ms)),
            ]);
        }
        rows.push((
            "First answer, with the load of the weights",
            ms(self.cold_load_ms),
        ));
        let rows = rows
            .into_iter()
            .map(|(name, value)| vec![name.to_string(), value]);
        let title = match self.mode {
            BenchMode::Sequential => "One item at a time",
            BenchMode::Batched => "All items at once",
        };
        let mut section = Section::new(title, &["Metric", "Value"], rows.collect());
        section.notes.push(format!(
            "{} items and {} answers in {:.3} s.",
            self.total_items, self.total_questions, speed.total_elapsed_secs
        ));
        section.to_table()
    }
}

/// Times one classifier.
#[derive(Debug)]
pub struct BenchmarkRunner<'a> {
    classifier: &'a LayaClassifier,
    mode: BenchMode,
    warmup_runs: usize,
    include_cold_load: bool,
}

impl<'a> BenchmarkRunner<'a> {
    pub fn new(classifier: &'a LayaClassifier) -> Self {
        Self {
            classifier,
            mode: BenchMode::Sequential,
            warmup_runs: 3,
            include_cold_load: false,
        }
    }

    pub fn with_mode(mut self, mode: BenchMode) -> Self {
        self.mode = mode;
        self
    }

    /// Untimed passes over the first items before the timed ones.
    pub fn with_warmup(mut self, warmup: usize) -> Self {
        self.warmup_runs = warmup;
        self
    }

    /// Count the cold load in the latencies and the throughput.
    pub fn with_cold_load(mut self, include: bool) -> Self {
        self.include_cold_load = include;
        self
    }

    /// Score `items` `iterations` times.
    pub fn run(
        &self,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
        iterations: usize,
    ) -> Result<BenchmarkReport> {
        if let Some(worker) = &self.classifier.config().worker {
            // What goes with a timing is lemmata's own: the device, the memory, the token budgets.
            bail!(
                "lemmata times only the models that it runs itself, and the Python code of its authors runs {}. `lemmata eval` scores it, and `lemmata classify --format jsonl` prints the latency of each item.",
                worker.model_id()
            );
        }
        if items.is_empty() {
            bail!("No items to time");
        }
        if questions.is_empty() {
            bail!("No questions to time");
        }
        if iterations == 0 {
            bail!("A timed run needs at least 1 iteration");
        }
        let mut timed = Timed::default();
        // The weights load with the first answer. This is that answer, so no later one waits.
        let mut routes = HashSet::new();
        for item in items {
            let text = item.state_text();
            let route = self
                .classifier
                .resolve_checkpoint_for_questions(&text, questions);
            if routes.insert(route.0) {
                timed.score(self.classifier, slice::from_ref(item), questions)?;
            }
        }
        let cold_load_ms = timed.elapsed.as_secs_f64() * 1000.0;
        if !self.include_cold_load {
            timed = Timed::default();
        }

        let pass = |timed: &mut Timed, items: &[DataItem]| match self.mode {
            BenchMode::Sequential => items
                .chunks(1)
                .try_for_each(|item| timed.score(self.classifier, item, questions)),
            BenchMode::Batched => timed.score(self.classifier, items, questions),
        };
        // A full batch, because a GPU compiles and allocates for the batch's shape.
        let warmup = &items[..items.len().min(native::batch_size().max(5))];
        for _ in 0..self.warmup_runs {
            pass(&mut Timed::default(), warmup)?;
        }
        for _ in 0..iterations {
            timed.answers.clear();
            pass(&mut timed, items)?;
        }

        let elapsed = timed.elapsed.as_secs_f64().max(1e-9);
        let total_items = timed.latencies_ms.len();
        let total_questions = total_items * questions.len();
        Ok(BenchmarkReport {
            mode: self.mode,
            total_items,
            total_questions,
            total_tokens: timed.tokens,
            throughput_items_per_sec: total_items as f64 / elapsed,
            throughput_questions_per_sec: total_questions as f64 / elapsed,
            throughput_tokens_per_sec: timed.tokens as f64 / elapsed,
            speed: SpeedStats::new(timed.latencies_ms, elapsed),
            cold_load_ms,
            answers: timed.answers,
        })
    }
}

#[derive(Default)]
struct Timed {
    elapsed: Duration,
    latencies_ms: Vec<f64>,
    tokens: usize,
    answers: Vec<(String, DecisionResult)>,
}

impl Timed {
    /// Score `items` in one call and add its time.
    fn score(
        &mut self,
        classifier: &LayaClassifier,
        items: &[DataItem],
        questions: &BTreeMap<String, Question>,
    ) -> Result<()> {
        let start = Instant::now();
        let answers = classifier.classify_batch(items, questions)?;
        let elapsed = start.elapsed();
        self.elapsed += elapsed;
        match items.len() {
            1 => self.latencies_ms.push(elapsed.as_secs_f64() * 1000.0),
            _ => self
                .latencies_ms
                .extend(answers.iter().map(|(_, result)| result.latency_ms)),
        }
        self.tokens += answers.iter().map(|(_, r)| r.input_tokens).sum::<usize>();
        self.answers.extend(answers);
        Ok(())
    }
}
