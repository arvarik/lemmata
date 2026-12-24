//! Drift between two data sets (`--compare-to`): whether the second one still looks like the
//! first. Each number comes with what it means and the value from which it matters.
//!
//! With many rows, every difference is significant, however small. So a measure only counts as a
//! shift when the difference is also big enough to change what a model does.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::Result;
use rayon::prelude::*;
use serde::Serialize;

use super::{DoctorFinding, DoctorOptions, FileRecord, Questions, finding, label_key, tokenizer};
use crate::datasource::DataItem;
use crate::engine::ClassifierConfig;
use crate::engine::dataset::{CheckSeverity, DeterministicRng};
use crate::model::{Checkpoint, native};

/// A difference this improbable by chance counts.
const P: f64 = 0.01;
const PERMUTATIONS: usize = 500;
/// Rows per file for the embedding measures.
// ponytail: the kernel matrix grows with the square of this. Take blocks when a shift in a rare
// kind of text must be found in a big file.
const SAMPLE: usize = 1000;

/// One number about the difference between the two files.
#[derive(Debug, Clone, Serialize)]
pub struct DriftMeasure {
    pub name: String,
    pub value: f64,
    /// How often chance alone gives a difference this big.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p_value: Option<f64>,
    pub shifted: bool,
    /// What the value means, and from which value it matters.
    pub meaning: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DriftReport {
    /// The file given with `--compare-to`. The input is the reference.
    pub other: FileRecord,
    pub reference_rows: usize,
    pub measures: Vec<DriftMeasure>,
    /// Columns of the text and the metadata that only one of the files has.
    pub new_columns: Vec<String>,
    pub missing_columns: Vec<String>,
    /// What was not compared, and why.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

impl DriftReport {
    pub(super) fn findings(&self) -> Option<DoctorFinding> {
        let shifted: Vec<&str> = self
            .measures
            .iter()
            .filter(|m| m.shifted)
            .map(|m| m.name.as_str())
            .collect();
        (!shifted.is_empty()).then(|| {
            finding(
                "DATA_DRIFT",
                CheckSeverity::Warn,
                0,
                format!("{} differs from the input: {}", self.other.path, shifted.join(", ")),
                "a model trained on the input can do worse there. Label some of its rows and add them to the training data",
                Vec::new(),
            )
        })
    }
}

pub(super) fn compare(
    items: &[DataItem],
    other_file: FileRecord,
    other: &[DataItem],
    questions: &Questions,
    opts: &DoctorOptions,
) -> Result<DriftReport> {
    let mut notes = Vec::new();
    let mut measures = Vec::new();
    for qid in questions.keys() {
        let (a, b) = (labels(items, qid, questions), labels(other, qid, questions));
        if a.is_empty() || b.is_empty() {
            notes.push(format!(
                "The labels of '{qid}' were not compared: one of the files has none."
            ));
            continue;
        }
        let (distance, chi_square, p) = label_shift(&a, &b);
        let shifted = distance >= 0.10 && p < P;
        measures.push(DriftMeasure {
            name: format!("labels.{qid}.total_variation"),
            value: distance,
            p_value: Some(p),
            shifted,
            meaning: "The share of rows whose label would have to change to give both files the same label mix. It matters from 0.10, with p below 0.01".into(),
        });
        measures.push(DriftMeasure {
            name: format!("labels.{qid}.chi_square"),
            value: chi_square,
            p_value: Some(p),
            shifted,
            meaning: "The test behind this p. It grows with the number of rows, so read the total variation for the size of the shift".into(),
        });
    }

    let characters = |items: &[DataItem]| -> Vec<f64> {
        items
            .iter()
            .map(|i| i.state_text().chars().count() as f64)
            .collect()
    };
    length_measures(
        "characters",
        &characters(items),
        &characters(other),
        &mut measures,
    );
    match opts.model.as_ref().map(tokenizer).transpose()?.flatten() {
        Some(tokenizer) => {
            let tokens = |items: &[DataItem]| -> Result<Vec<f64>> {
                let count = |i: &DataItem| Ok(tokenizer.encode(&*i.state_text(), false).map_err(|e| anyhow::anyhow!(e))?.len() as f64);
                items.par_iter().map(count).collect()
            };
            length_measures("tokens", &tokens(items)?, &tokens(other)?, &mut measures);
        }
        None => notes.push("Token lengths and embeddings need a model with installed weights: name it with --checkpoint.".into()),
    }

    if let Some(spec) = &opts.model
        && spec.family != Checkpoint::AutoRoute
        && native::uses_native(spec.family, &spec.base_weights_dir())
        && items.len().min(other.len()) >= 2
    {
        let model = native::shared_with_adapter(
            spec.family,
            &spec.base_weights_dir(),
            spec.adapter_dir.as_deref(),
        )?;
        let strategy = opts
            .chunk_strategy
            .unwrap_or_else(|| ClassifierConfig::with_model_spec(spec).chunk_strategy);
        let embed = |items: &[DataItem]| -> Result<Vec<Vec<f32>>> {
            let mut order: Vec<usize> = (0..items.len()).collect();
            DeterministicRng::new(opts.seed).shuffle(&mut order);
            order.truncate(SAMPLE);
            native::map_items(&order, |&i| model.embed(&items[i].state_text(), strategy))
                .into_iter()
                .collect()
        };
        let (a, b) = (embed(items)?, embed(other)?);
        measures.extend(embedding_measures(&a, &b, opts.seed));
    }

    let (known, unknown) = unknown_words(items, other);
    measures.push(DriftMeasure {
        name: "words.unknown_share".into(),
        value: unknown,
        p_value: None,
        shifted: unknown >= known + 0.05 && unknown >= 1.5 * known,
        meaning: format!("The share of words that the input never uses. For new rows like the input's own it is {known:.3}. It matters from 0.05 above that, and 1.5 times it"),
    });

    let (ours, theirs) = (columns(items), columns(other));
    let (new_columns, new_p) = absent(&theirs, other.len(), &ours, items.len());
    let (missing_columns, missing_p) = absent(&ours, items.len(), &theirs, other.len());
    for (name, columns, p, whose) in [
        ("columns.new", &new_columns, new_p, "the other file"),
        ("columns.missing", &missing_columns, missing_p, "the input"),
    ] {
        let list = if columns.is_empty() {
            String::new()
        } else {
            format!(": {}", columns.join(", "))
        };
        measures.push(DriftMeasure {
            name: name.into(),
            value: columns.len() as f64,
            p_value: (!columns.is_empty()).then_some(p),
            shifted: p < P,
            meaning: format!("Columns that only {whose} has{list}. One matters with p below {P}. A column that few rows have can be absent by chance"),
        });
    }
    Ok(DriftReport {
        other: other_file,
        reference_rows: items.len(),
        measures,
        new_columns,
        missing_columns,
        notes,
    })
}

/// How many rows have each label of a question. Each label of a list counts.
fn labels(items: &[DataItem], qid: &str, questions: &Questions) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for item in items {
        if let Some(label) = label_key(item, qid, &questions[qid]) {
            for label in label.split(" + ") {
                *counts.entry(label.to_string()).or_default() += 1;
            }
        }
    }
    counts
}

/// Total variation distance, chi-square statistic, and its p-value for two label counts.
fn label_shift(a: &BTreeMap<String, usize>, b: &BTreeMap<String, usize>) -> (f64, f64, f64) {
    let (n, m) = (
        a.values().sum::<usize>() as f64,
        b.values().sum::<usize>() as f64,
    );
    let count = |of: &BTreeMap<String, usize>, label: &String| *of.get(label).unwrap_or(&0) as f64;
    let labels: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    let distance = labels
        .iter()
        .map(|l| (count(a, l) / n - count(b, l) / m).abs())
        .sum::<f64>()
        / 2.0;
    // The chi-square test needs about 5 expected rows per label, so rare labels count together.
    let (mut cells, mut rare) = (Vec::new(), (0.0, 0.0));
    for label in labels {
        let (x, y) = (count(a, label), count(b, label));
        if (x + y) * n.min(m) / (n + m) < 5.0 {
            rare = (rare.0 + x, rare.1 + y);
        } else {
            cells.push((x, y));
        }
    }
    if rare.0 + rare.1 > 0.0 {
        cells.push(rare);
    }
    let statistic: f64 = cells
        .iter()
        .map(|(x, y)| {
            let share = (x + y) / (n + m);
            (x - n * share).powi(2) / (n * share) + (y - m * share).powi(2) / (m * share)
        })
        .sum();
    let p = if cells.len() < 2 {
        1.0
    } else {
        chi_square_p(statistic, cells.len() - 1)
    };
    (distance, statistic, p)
}

fn length_measures(unit: &str, a: &[f64], b: &[f64], measures: &mut Vec<DriftMeasure>) {
    let (ks, ks_p) = kolmogorov_smirnov(a, b);
    let (psi, psi_p) = population_stability(a, b);
    let shifted = psi >= 0.10 && ks_p < P;
    measures.push(DriftMeasure {
        name: format!("length.{unit}.ks"),
        value: ks,
        p_value: Some(ks_p),
        shifted,
        meaning: format!("The biggest gap between the shares of texts up to some length in {unit}: 0 is the same lengths, 1 is no overlap. It matters with p below 0.01 and a PSI from 0.10"),
    });
    measures.push(DriftMeasure {
        name: format!("length.{unit}.psi"),
        value: psi,
        p_value: Some(psi_p),
        shifted,
        meaning: "The population stability index over ten length bins of the input: below 0.10 is stable, from 0.25 is a big shift. With few rows, chance alone reaches 0.10, which p shows".into(),
    });
}

/// Two-sample Kolmogorov-Smirnov statistic and its asymptotic p-value.
fn kolmogorov_smirnov(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (a, b) = (sorted(a), sorted(b));
    let up_to =
        |of: &[f64], x: f64| of.partition_point(|v| *v <= x) as f64 / of.len().max(1) as f64;
    let gap = a
        .iter()
        .chain(&b)
        .map(|&x| (up_to(&a, x) - up_to(&b, x)).abs())
        .fold(0.0, f64::max);
    let t = gap * ((a.len() * b.len()) as f64 / (a.len() + b.len()).max(1) as f64).sqrt();
    // The alternating series does not converge for a tiny t, where p is 1 to 12 digits.
    let p = if t < 0.2 {
        1.0
    } else {
        2.0 * (1..=100)
            .map(|k| (-1f64).powi(k - 1) * (-2.0 * f64::from(k * k) * t * t).exp())
            .sum::<f64>()
    };
    (gap, p.clamp(0.0, 1.0))
}

fn sorted(values: &[f64]) -> Vec<f64> {
    let mut values = values.to_vec();
    values.sort_by(f64::total_cmp);
    values
}

/// The population stability index over the tenths of `a`, and how often chance alone reaches it:
/// scaled by the sample sizes, it follows a chi-square distribution when nothing changed.
fn population_stability(a: &[f64], b: &[f64]) -> (f64, f64) {
    let ordered = sorted(a);
    let mut edges: Vec<f64> = (1..10)
        .map(|tenth| ordered[(ordered.len() * tenth / 10).min(ordered.len() - 1)])
        .collect();
    edges.dedup();
    let shares = |values: &[f64]| -> Vec<f64> {
        let mut counts = vec![0.5; edges.len() + 1]; // half a row each, so that no share is 0
        for v in values {
            counts[edges.partition_point(|edge| edge <= v)] += 1.0;
        }
        let total: f64 = counts.iter().sum();
        counts.iter().map(|c| c / total).collect()
    };
    let psi: f64 = shares(a)
        .iter()
        .zip(shares(b))
        .map(|(p, q)| (p - q) * (p / q).ln())
        .sum();
    let scale = 1.0 / a.len() as f64 + 1.0 / b.len() as f64;
    (psi, chi_square_p(psi / scale, edges.len()))
}

/// The upper tail of the chi-square distribution.
fn chi_square_p(statistic: f64, degrees: usize) -> f64 {
    upper_gamma(degrees as f64 / 2.0, statistic / 2.0)
}

/// The regularized upper incomplete gamma function Q(a, x): a series for small x, else a
/// continued fraction (Numerical Recipes, 6.2).
fn upper_gamma(a: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    let front = (a * x.ln() - x - ln_gamma(a)).exp();
    if x < a + 1.0 {
        let (mut term, mut sum, mut n) = (1.0 / a, 1.0 / a, a);
        while term > sum * 1e-15 {
            n += 1.0;
            term *= x / n;
            sum += term;
        }
        return (1.0 - front * sum).clamp(0.0, 1.0);
    }
    let mut b = x + 1.0 - a;
    let mut c = 1e300;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..1000 {
        let an = -f64::from(i) * (f64::from(i) - a);
        b += 2.0;
        d = 1.0 / (an * d + b);
        c = b + an / c;
        h *= d * c;
        if (d * c - 1.0).abs() < 1e-15 {
            break;
        }
    }
    (front * h).clamp(0.0, 1.0)
}

/// ln Γ(x) for x > 0, by Lanczos' approximation.
fn ln_gamma(x: f64) -> f64 {
    const C: [f64; 6] = [
        76.180_091_729_471_46,
        -86.505_320_329_416_77,
        24.014_098_240_830_91,
        -1.231_739_572_450_155,
        0.120_865_097_386_617_9e-2,
        -0.539_523_938_495_3e-5,
    ];
    let t = x + 5.5;
    let series: f64 = C.iter().zip(1..).map(|(c, i)| c / (x + f64::from(i))).sum();
    (x + 0.5) * t.ln() - t + (2.506_628_274_631_000_5 * (1.000_000_000_190_015 + series) / x).ln()
}

fn embedding_measures(a: &[Vec<f32>], b: &[Vec<f32>], seed: u64) -> [DriftMeasure; 2] {
    let rows: Vec<&Vec<f32>> = a.iter().chain(b).collect();
    let dot =
        |x: &[f32], y: &[f32]| -> f64 { x.iter().zip(y).map(|(x, y)| f64::from(x * y)).sum() };
    let products: Vec<Vec<f64>> = rows
        .par_iter()
        .map(|x| rows.iter().map(|y| dot(x, y)).collect())
        .collect();
    // With the plain product as kernel, the statistic is the squared distance of the centroids.
    let (centroids, centroid_p) = two_sample(&products, a.len(), seed);
    let spread = {
        let within = |range: std::ops::Range<usize>| {
            let n = range.len() as f64;
            let all: f64 = range
                .clone()
                .map(|i| range.clone().map(|j| products[i][j]).sum::<f64>())
                .sum();
            (range.map(|i| products[i][i]).sum::<f64>() - all / n) / (n - 1.0)
        };
        (within(0..a.len()) + within(a.len()..rows.len())) / 2.0
    };
    let squared =
        |i: usize, j: usize| (products[i][i] + products[j][j] - 2.0 * products[i][j]).max(0.0);
    let mut distances: Vec<f64> = (0..rows.len())
        .flat_map(|i| (0..i).map(move |j| (i, j)))
        .map(|(i, j)| squared(i, j))
        .collect();
    let middle = distances.len() / 2;
    let median = *distances.select_nth_unstable_by(middle, f64::total_cmp).1;
    let kernel: Vec<Vec<f64>> = (0..rows.len())
        .into_par_iter()
        .map(|i| {
            (0..rows.len())
                .map(|j| (-squared(i, j) / median.max(1e-12)).exp())
                .collect()
        })
        .collect();
    let (mmd, mmd_p) = two_sample(&kernel, a.len(), seed);
    let distance = (centroids.max(0.0) / spread.max(1e-12)).sqrt();
    [
        DriftMeasure {
            name: "embedding.centroid_distance".into(),
            value: distance,
            p_value: Some(centroid_p),
            shifted: distance >= 0.25 && centroid_p < P,
            meaning: "How far the mean text moved, compared with the usual distance of a text from its mean: 0 is not at all. It matters from 0.25, with p below 0.01".into(),
        },
        DriftMeasure {
            name: "embedding.mmd".into(),
            value: mmd,
            p_value: Some(mmd_p),
            shifted: mmd >= 0.02 && mmd_p < P,
            meaning: "The maximum mean discrepancy: it also sees a new kind of text that leaves the mean in place. 0 is the same mix of texts, and 1 is nothing in common. It matters from 0.02, with p below 0.01".into(),
        },
    ]
}

/// The unbiased squared distance between the means of the first `n` rows and of the others, in
/// the space of `kernel` (the squared MMD of Gretton et al. 2012), and its permutation p-value.
fn two_sample(kernel: &[Vec<f64>], n: usize, seed: u64) -> (f64, f64) {
    let m = kernel.len() - n;
    let everything: f64 = kernel.iter().flatten().sum();
    let row_sums: Vec<f64> = kernel.iter().map(|row| row.iter().sum()).collect();
    let diagonal: f64 = (0..kernel.len()).map(|i| kernel[i][i]).sum();
    let statistic = |first: &[usize]| {
        let within: f64 = first
            .iter()
            .map(|&i| first.iter().map(|&j| kernel[i][j]).sum::<f64>())
            .sum();
        let own: f64 = first.iter().map(|&i| kernel[i][i]).sum();
        let across = first.iter().map(|&i| row_sums[i]).sum::<f64>() - within;
        let others = everything - within - 2.0 * across;
        let (n, m) = (n as f64, m as f64);
        (within - own) / (n * (n - 1.0)) + (others - (diagonal - own)) / (m * (m - 1.0))
            - 2.0 * across / (n * m)
    };
    let mut order: Vec<usize> = (0..kernel.len()).collect();
    let observed = statistic(&order[..n]);
    let mut rng = DeterministicRng::new(seed);
    let shuffles: Vec<Vec<usize>> = (0..PERMUTATIONS)
        .map(|_| {
            rng.shuffle(&mut order);
            order[..n].to_vec()
        })
        .collect();
    let at_least = shuffles
        .par_iter()
        .filter(|first| statistic(first) >= observed)
        .count();
    (observed, (at_least + 1) as f64 / (PERMUTATIONS + 1) as f64)
}

/// The share of words that the input never uses: in new rows like its own (each fifth of the
/// input against the rest), and in the other file.
fn unknown_words(items: &[DataItem], other: &[DataItem]) -> (f64, f64) {
    let words = |item: &DataItem| -> Vec<String> {
        let text = item.state_text().to_lowercase();
        text.split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .map(String::from)
            .collect()
    };
    // Each word's fifth, or none when several fifths use it.
    let mut vocabulary: HashMap<String, Option<usize>> = HashMap::new();
    let mut uses: HashMap<String, usize> = HashMap::new();
    for (i, item) in items.iter().enumerate() {
        for word in words(item) {
            let fifth = vocabulary.entry(word.clone()).or_insert(Some(i % 5));
            if *fifth != Some(i % 5) {
                *fifth = None;
            }
            *uses.entry(word).or_default() += 1;
        }
    }
    let share = |part: usize, all: usize| part as f64 / all.max(1) as f64;
    let alone = uses
        .iter()
        .filter(|(word, _)| vocabulary[*word].is_some())
        .map(|(_, n)| n)
        .sum();
    let theirs: Vec<String> = other.iter().flat_map(words).collect();
    let unknown = theirs
        .iter()
        .filter(|w| !vocabulary.contains_key(*w))
        .count();
    (
        share(alone, uses.values().sum()),
        share(unknown, theirs.len()),
    )
}

/// How many rows have each column of the text and the metadata.
fn columns(items: &[DataItem]) -> BTreeMap<String, usize> {
    let mut rows = BTreeMap::new();
    for item in items {
        let state = item.state.as_object().into_iter().flat_map(|s| s.keys());
        let state = state.map(|k| format!("state.{k}"));
        let metadata = item.metadata.keys().map(|k| format!("metadata.{k}"));
        for column in state.chain(metadata) {
            *rows.entry(column).or_default() += 1;
        }
    }
    rows
}

/// The columns of `a` that `b` does not have, and how often chance alone would leave one of them
/// out of `b`. `n` and `m` are the numbers of rows.
fn absent(
    a: &BTreeMap<String, usize>,
    n: usize,
    b: &BTreeMap<String, usize>,
    m: usize,
) -> (Vec<String>, f64) {
    let only: Vec<_> = a.iter().filter(|(c, _)| !b.contains_key(*c)).collect();
    let by_chance = |rows: usize| (1.0 - rows as f64 / n as f64).powi(m as i32);
    // The more columns there are, the more often one of them is absent.
    let p = only
        .iter()
        .map(|(_, rows)| by_chance(**rows) * a.len() as f64);
    let p = p.fold(1.0, f64::min);
    (only.into_iter().map(|(c, _)| c.clone()).collect(), p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Question;
    use serde_json::json;

    fn close(a: f64, b: f64, tolerance: f64) {
        assert!((a - b).abs() < tolerance, "{a} is not {b}");
    }

    /// Against published tables and scipy 1.14.
    #[test]
    fn the_statistics_match_known_values() {
        for (statistic, degrees, p) in [
            (3.841_459, 1, 0.05),
            (9.210_340, 2, 0.01),
            (16.918_978, 9, 0.05),
            (0.5, 9, 0.999_970),
        ] {
            close(chi_square_p(statistic, degrees), p, 1e-5);
        }
        close(ln_gamma(5.0), 24f64.ln(), 1e-9);
        close(ln_gamma(0.5), std::f64::consts::PI.sqrt().ln(), 1e-9);

        let counts =
            |a: usize, b: usize| BTreeMap::from([("x".to_string(), a), ("y".to_string(), b)]);
        let (distance, statistic, p) = label_shift(&counts(30, 70), &counts(50, 50));
        close(distance, 0.2, 1e-12);
        close(statistic, 8.333_333, 1e-5); // chi2_contingency([[30, 70], [50, 50]], correction=False)
        close(p, 0.003_892, 1e-5);
        // Two rows of ten with one of four rare labels are chance, so the rare ones count together.
        let counts = |n: &[usize]| -> BTreeMap<String, usize> {
            n.iter()
                .enumerate()
                .map(|(i, n)| (i.to_string(), *n))
                .collect()
        };
        let rare = counts(&[600, 360, 10, 10, 10, 10]);
        close(label_shift(&rare, &counts(&[5, 3, 2])).2, 0.520_8, 1e-3);

        let range = |from: i32, to: i32| (from..to).map(f64::from).collect::<Vec<_>>();
        let (gap, p) = kolmogorov_smirnov(&range(0, 10), &range(5, 15)); // ks_2samp(.., method="asymp")
        close(gap, 0.5, 1e-12);
        close(p, 0.164_079, 1e-4);
        assert_eq!(kolmogorov_smirnov(&range(0, 50), &range(0, 50)), (0.0, 1.0));
        close(
            population_stability(&range(0, 500), &range(0, 500)).0,
            0.0,
            1e-12,
        );
        assert!(population_stability(&range(0, 500), &range(250, 750)).0 > 0.25);
    }

    /// A big difference between a few rows is chance, and a small one between many does not matter.
    #[test]
    fn a_shift_is_too_big_for_chance_and_big_enough_to_matter() {
        let questions = Questions::from([(
            "team".to_string(),
            Question::new_choice("?", vec!["x".into(), "y".into()]),
        )]);
        // Of each 20 rows, `x` have the label `x`, and `longer` have one or more words more.
        let rows = |n: usize, x: usize, longer: usize, words: usize| -> Vec<DataItem> {
            (0..n)
                .map(|i| {
                    let more = if i % 20 < longer { words } else { 0 };
                    let text = "word ".repeat(1 + i % 10 + more);
                    let mut item = DataItem::new(i.to_string(), text.into(), "");
                    let label = if i % 20 < x { "x" } else { "y" };
                    item.ground_truth = Some(BTreeMap::from([("team".into(), json!(label))]));
                    item
                })
                .collect()
        };
        for (n, (x, longer, words), big, proven) in [
            (20, (14, 20, 2), true, false),
            (400, (14, 20, 2), true, true),
            (4000, (11, 4, 1), false, true),
        ] {
            let file = FileRecord {
                path: "other.jsonl".into(),
                sha256: String::new(),
                rows: n,
            };
            let (a, b) = (rows(n, 10, 0, 0), rows(n, x, longer, words));
            let opts = DoctorOptions::new("rows.jsonl");
            let report = compare(&a, file, &b, &questions, &opts).unwrap();
            for name in ["labels.team.total_variation", "length.characters.psi"] {
                let m = report.measures.iter().find(|m| m.name == name).unwrap();
                let found = (m.value >= 0.10, m.p_value.unwrap() < P, m.shifted);
                assert_eq!(found, (big, proven, big && proven), "{n} rows: {m:?}");
            }
        }
    }

    /// Names and numbers are always new words, so other new words matter well above their share only.
    #[test]
    fn new_words_matter_from_one_and_a_half_times_the_usual_share() {
        // Texts of 12 words, and `own` of them are in no other text.
        let rows = |file: &str, own: usize| -> Vec<DataItem> {
            (0..50)
                .map(|i| {
                    let word = |k| {
                        if k < own {
                            format!("{file}{i}x{k} ")
                        } else {
                            format!("w{k} ")
                        }
                    };
                    let text: String = (0..12).map(word).collect();
                    DataItem::new(i.to_string(), text.into(), "")
                })
                .collect()
        };
        let file = |path: &str| FileRecord {
            path: path.into(),
            sha256: String::new(),
            rows: 50,
        };
        for (own, shifted) in [(5, false), (7, true)] {
            let (a, b) = (rows("a", 4), rows("b", own));
            let opts = DoctorOptions::new("rows.jsonl");
            let report = compare(&a, file("b"), &b, &Questions::new(), &opts).unwrap();
            let words = report.measures.iter();
            let m = words.into_iter().find(|m| m.name == "words.unknown_share");
            assert_eq!(m.unwrap().shifted, shifted, "{m:?}");
        }
    }

    #[test]
    fn a_rare_column_can_be_absent_by_chance_and_a_usual_one_cannot() {
        let rows = |rare: usize, usual: &str| -> Vec<DataItem> {
            let state = |i: usize| {
                if i < rare {
                    json!({"note": "x"})
                } else {
                    json!({usual: "x"})
                }
            };
            (0..100)
                .map(|i| DataItem::new(i.to_string(), state(i), ""))
                .collect()
        };
        let missing =
            |a: &[DataItem], b: &[DataItem]| absent(&columns(a), a.len(), &columns(b), b.len());
        let (only, p) = missing(&rows(1, "text"), &rows(0, "text"));
        assert!(only == ["state.note"] && p > 0.5, "{only:?} {p}");
        let (only, p) = missing(&rows(1, "text"), &rows(0, "body"));
        assert!(
            only == ["state.note", "state.text"] && p < 1e-9,
            "{only:?} {p}"
        );
        assert_eq!(
            missing(&rows(0, "text"), &rows(1, "text")),
            (Vec::new(), 1.0)
        );
    }

    #[test]
    fn an_embedding_shift_is_told_from_chance_and_the_seed_fixes_it() {
        let mut rng = DeterministicRng::new(1);
        let mut cloud = |n: usize, at: f64| -> Vec<Vec<f32>> {
            let mut coordinate =
                |i: usize| (rng.next_f64() - 0.5 + if i == 0 { at } else { 0.0 }) as f32;
            (0..n)
                .map(|_| (0..8).map(&mut coordinate).collect())
                .collect()
        };
        let (a, same, moved) = (cloud(80, 0.0), cloud(60, 0.0), cloud(60, 0.6));
        let shifted =
            |b: &[Vec<f32>]| embedding_measures(&a, b, 42).map(|m| (m.shifted, m.value, m.p_value));
        assert!(shifted(&same).iter().all(|m| !m.0), "{:?}", shifted(&same));
        assert!(shifted(&moved).iter().all(|m| m.0), "{:?}", shifted(&moved));
        assert_eq!(shifted(&moved), shifted(&moved));
        // Four rows and four others fall into two such groups too often by chance. A small step
        // between many rows is no chance, but it does not matter.
        let few = embedding_measures(&cloud(4, 0.0), &cloud(4, 3.0), 42);
        assert!(few.iter().all(|m| m.value >= 0.25 && !m.shifted), "{few:?}");
        let small = embedding_measures(&cloud(300, 0.0), &cloud(300, 0.15), 42);
        let proven = |m: &DriftMeasure| m.p_value.unwrap() < P && !m.shifted;
        assert!(small.iter().all(proven), "{small:?}");
    }
}
