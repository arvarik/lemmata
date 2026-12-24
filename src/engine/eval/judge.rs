//! One answer against its gold label. Every loop that scores answers judges them here.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result, bail};
use serde_json::Value;

use crate::engine::metrics::{P_FLOOR, parse_noul_ground_truth};
use crate::engine::probe::probe_labels;
use crate::model::{DecisionAnswer, Question, QuestionType};

/// A gold label that the question's schema has.
#[derive(Debug, Clone, PartialEq)]
pub struct Gold {
    /// Indices into [`QuestionJudge::labels`], ascending. One index, except for a multi-label
    /// gold set, which can also be empty.
    pub labels: Vec<usize>,
    /// The gold level of a `score` question. It can lie between two levels (a mean of raters).
    pub score: Option<f64>,
}

/// One answer judged against its gold label.
#[derive(Debug, Clone, PartialEq)]
pub struct Judged {
    /// The predicted label, or the predicted set: indices into [`QuestionJudge::labels`],
    /// ascending. A `score` predicts the level nearest to its expected value (a half rounds up),
    /// and a `noul` predicts true from 0.5.
    pub predicted: Vec<usize>,
    /// The gold label, or the gold set, as in `predicted`.
    pub gold: Vec<usize>,
    /// A set is compared, because the answer or the gold label is one.
    pub multi_label: bool,
    /// `predicted` equals `gold`. A set must match exactly, without a missing or an extra label.
    /// A `score` is right when `score_error` is below 0.5, so a tie between two levels is not.
    pub correct: bool,
    /// The model's probability that `predicted` is right, 0 to 1. This is
    /// [`winning_probability`](crate::engine::metrics::winning_probability): the largest option
    /// probability, unless cost weights chose another label or a `score`'s mean is not its mode.
    /// It leaves the cost weights out of a `noul` probability too. For a set, it is the largest
    /// label probability.
    pub confidence: f64,
    /// The largest probability that the answer gives an option, 0 to 1, with the cost weights of a
    /// `noul`. `defer` keeps the answers where it is high, so the risk-coverage curve ranks by it.
    pub top_probability: f64,
    /// The probability of the gold label, 0 to 1. `None` for a set.
    pub p_gold: Option<f64>,
    /// Negative natural log of the gold label's probability, 0 to 9.9 (see [`P_FLOOR`]). For a
    /// set, the mean over the labels of each label's binary log loss. `None` when the gold label
    /// is a set and the answer is not: one distribution over labels gives a set no probability.
    pub nll: Option<f64>,
    /// Squared error of the probabilities. `choice` and `score` sum it over the options (0 to 2),
    /// `noul` takes it for `true` (0 to 1), and a set takes the mean over the labels (0 to 1).
    /// `None` as in `nll`.
    pub brier: Option<f64>,
    /// Partial credit, 0 to 1. `choice` and `noul`: the probability of the gold label. A set: the
    /// mean probability of its labels, or 1 minus the largest probability for an empty set.
    /// `score`: 1 minus the error divided by the top level.
    pub soft_accuracy: f64,
    /// `score` only: distance from the expected level to the gold level, in levels.
    pub score_error: Option<f64>,
}

impl Judged {
    /// Whether ECE, ACE, MCE, and the reliability bins cover the answer: a `choice` of one label,
    /// or a `noul`. A set has no one confidence, and a `score` is a mean of its levels.
    pub fn has_calibration(&self) -> bool {
        !self.multi_label && self.score_error.is_none()
    }
}

/// Judges the answers to one question.
#[derive(Debug, Clone)]
pub struct QuestionJudge {
    qtype: QuestionType,
    labels: Vec<String>,
    /// Label index of each label, its lowercase form, and the lowercase text of its choice option.
    index: HashMap<String, usize>,
    /// Cost weights of `false` and `true`. A classifier with `cost_weights` moves its `noul`
    /// probability by them.
    noul_weights: [f64; 2],
}

impl QuestionJudge {
    /// `cost_weights` are the classifier's ([`ClassifierConfig`](crate::engine::ClassifierConfig)),
    /// empty when it has none.
    pub fn new(qid: &str, question: &Question, cost_weights: &BTreeMap<String, f64>) -> Self {
        let labels = probe_labels(question);
        let options = match question.qtype {
            QuestionType::Choice => question.render_options(),
            _ => Vec::new(),
        };
        let mut index = HashMap::new();
        // Exact names go in first, so labels that differ only in case stay apart.
        for (i, label) in labels.iter().enumerate() {
            index.entry(label.trim().to_string()).or_insert(i);
        }
        for names in [&labels, &options] {
            for (i, name) in names.iter().enumerate() {
                index.entry(name.trim().to_lowercase()).or_insert(i);
            }
        }
        // `--labels "billing: refunds"` makes one label of both parts, and data then has `billing`.
        // A first part that two labels share names neither.
        let mut first_parts: HashMap<String, Option<usize>> = HashMap::new();
        for (i, label) in labels.iter().enumerate() {
            if let Some((first, _)) = label.split_once(':') {
                first_parts
                    .entry(first.trim().to_lowercase())
                    .and_modify(|i| *i = None)
                    .or_insert(Some(i));
            }
        }
        for (first, i) in first_parts {
            if let Some(i) = i {
                index.entry(first).or_insert(i);
            }
        }
        let weight = |key: &str| cost_weights.get(key).copied();
        Self {
            qtype: question.qtype,
            labels,
            index,
            noul_weights: [
                weight("false").unwrap_or(1.0),
                weight("true").or_else(|| weight(qid)).unwrap_or(1.0),
            ],
        }
    }

    /// The question's labels in schema order: the choice labels, the levels from `"0"`, or
    /// `"false"` and `"true"`.
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    pub fn qtype(&self) -> QuestionType {
        self.qtype
    }

    /// What a wrong `true` and a missed `true` cost: the classifier's cost weights of `false` and
    /// `true`, and 1 without them.
    pub(super) fn noul_costs(&self) -> [f64; 2] {
        self.noul_weights
    }

    /// The gold label in the `value` that
    /// [`resolve_ground_truth_for_question`](crate::engine::resolve_ground_truth_for_question)
    /// finds for an item. `Ok(None)` when the item has none: no value, `null`, or a blank text.
    /// An error says why the value is not a label of this question. A choice takes a label or its
    /// option text, in any case, or an array of them. A score takes a number from 0 to the top
    /// level. A noul takes what [`parse_noul_ground_truth`] takes.
    pub fn gold(&self, value: Option<&Value>) -> Result<Option<Gold>, String> {
        let value = match value {
            None | Some(Value::Null) => return Ok(None),
            Some(Value::String(text)) if text.trim().is_empty() => return Ok(None),
            Some(value) => value,
        };
        let labels = match self.qtype {
            QuestionType::Choice => {
                let values = match value {
                    Value::Array(values) => values.as_slice(),
                    one => std::slice::from_ref(one),
                };
                let find = |v: &Value| match v {
                    Value::String(name) => self.find(name),
                    // Labels such as "1" and "true" can be written without quotes.
                    Value::Number(_) | Value::Bool(_) => self.find(&v.to_string()),
                    _ => None,
                };
                let mut labels = values
                    .iter()
                    .map(|v| find(v).ok_or_else(|| format!("{v} is not a label")))
                    .collect::<Result<Vec<usize>, String>>()?;
                labels.sort_unstable();
                labels.dedup();
                labels
            }
            QuestionType::Noul => match parse_noul_ground_truth(value) {
                Some(truth) => vec![usize::from(truth)],
                None => return Err(format!("{value} is not true or false")),
            },
            QuestionType::Score => {
                let top = self.labels.len() as f64 - 1.0;
                let level = value
                    .as_f64()
                    .or_else(|| value.as_str()?.trim().parse().ok())
                    .filter(|y| (0.0..=top).contains(y))
                    .ok_or_else(|| format!("{value} is not a level from 0 to {top}"))?;
                // 4 decimals, as answers have: JSON keeps those exactly.
                let level = (level * 1e4).round() / 1e4;
                return Ok(Some(Gold {
                    labels: vec![level.round() as usize],
                    score: Some(level),
                }));
            }
        };
        Ok(Some(Gold {
            labels,
            score: None,
        }))
    }

    /// The index of the label that `name` names, in any case: the label, the text of its option, or
    /// its part before the first colon when no other label shares it.
    pub fn find(&self, name: &str) -> Option<usize> {
        let name = name.trim();
        let exact = self.index.get(name);
        exact
            .or_else(|| self.index.get(&name.to_lowercase()))
            .copied()
    }

    /// [`Self::find`] for the text of an option that can have another description than here: its longest
    /// part before a colon that names a label counts.
    pub(crate) fn find_option(&self, option: &str) -> Option<usize> {
        let mut ends = option.rmatch_indices(':').map(|(end, _)| end);
        let part = || ends.find_map(|end| self.find(&option[..end]));
        self.find(option).or_else(part)
    }

    /// The label or the set that `answer` predicts, as in [`Judged::predicted`]. Fails when
    /// `answer` does not answer this question: another type, no value, or an unknown label.
    pub fn predicted(&self, answer: &DecisionAnswer) -> Result<Vec<usize>> {
        if answer.qtype != self.qtype {
            bail!(
                "this is a {:?} answer to a {:?} question",
                answer.qtype,
                self.qtype
            );
        }
        match self.qtype {
            QuestionType::Choice => {
                let names = match (&answer.selected_labels, &answer.choice) {
                    (Some(set), _) => set.as_slice(),
                    (None, Some(one)) => std::slice::from_ref(one),
                    (None, None) => bail!("the answer names no label"),
                };
                let mut labels = names
                    .iter()
                    .map(|name| {
                        self.find(name)
                            .with_context(|| format!("the schema has no label '{name}'"))
                    })
                    .collect::<Result<Vec<usize>>>()?;
                labels.sort_unstable();
                labels.dedup();
                Ok(labels)
            }
            QuestionType::Score => {
                let top = self.labels.len().checked_sub(1);
                let level = expected_level(answer)?.round().max(0.0) as usize;
                Ok(vec![level.min(top.context("the question has no levels")?)])
            }
            QuestionType::Noul => Ok(vec![usize::from(noul(answer)? >= 0.5)]),
        }
    }

    /// Judge `answer` against `gold`, from [`Self::gold`]. Fails as [`Self::predicted`] does, and
    /// when the answer has no probability from 0 to 1 for a label.
    pub fn judge(&self, answer: &DecisionAnswer, gold: &Gold) -> Result<Judged> {
        let predicted = self.predicted(answer)?;
        let probs = self.probabilities(answer)?;
        let is_set = answer.selected_labels.is_some();
        let multi_label = is_set || gold.labels.len() != 1;
        let in_gold = |i: usize| gold.labels.binary_search(&i).is_ok();
        let largest = probs.iter().copied().fold(0.0, f64::max);
        let log_loss = |p: f64| -p.max(P_FLOOR).ln();
        let squared_error = |i: usize| (probs[i] - f64::from(in_gold(i))).powi(2);
        let k = probs.len() as f64;

        let p_gold = (!multi_label).then(|| probs[gold.labels[0]]);
        let score_error = match gold.score {
            Some(level) => Some((expected_level(answer)? - level).abs()),
            None => None,
        };
        Ok(Judged {
            correct: match score_error {
                Some(error) => error < 0.5,
                None => predicted == gold.labels,
            },
            top_probability: match answer.noul {
                Some(p) if self.qtype == QuestionType::Noul => p.max(1.0 - p),
                _ => largest,
            },
            confidence: match predicted.as_slice() {
                [one] if !is_set => probs[*one],
                _ => largest,
            },
            nll: match p_gold {
                Some(p) => Some(log_loss(p)),
                None => is_set.then(|| {
                    let of = |i: usize| if in_gold(i) { probs[i] } else { 1.0 - probs[i] };
                    (0..probs.len()).map(|i| log_loss(of(i))).sum::<f64>() / k
                }),
            },
            brier: match self.qtype {
                QuestionType::Noul => Some(squared_error(1)),
                _ if multi_label && !is_set => None,
                _ => {
                    let sum: f64 = (0..probs.len()).map(squared_error).sum();
                    Some(if is_set { sum / k } else { sum })
                }
            },
            soft_accuracy: match (score_error, p_gold) {
                (Some(error), _) => {
                    (1.0 - error / (self.labels.len() - 1).max(1) as f64).clamp(0.0, 1.0)
                }
                (None, Some(p)) => p,
                (None, None) if gold.labels.is_empty() => 1.0 - largest,
                (None, None) => {
                    gold.labels.iter().map(|&i| probs[i]).sum::<f64>() / gold.labels.len() as f64
                }
            },
            p_gold,
            score_error,
            multi_label,
            gold: gold.labels.clone(),
            predicted,
        })
    }

    /// `labels` as a data file writes them: a string, a level, or a truth value, and an array for
    /// a set.
    pub(super) fn value(&self, labels: &[usize], set: bool) -> Value {
        let one = |&i: &usize| match self.qtype {
            QuestionType::Choice => Value::from(self.labels[i].as_str()),
            QuestionType::Score => Value::from(i),
            QuestionType::Noul => Value::from(i == 1),
        };
        match labels {
            [label] if !set => one(label),
            _ => labels.iter().map(one).collect(),
        }
    }

    /// The probability of each label, without the cost weights.
    pub(super) fn probabilities(&self, answer: &DecisionAnswer) -> Result<Vec<f64>> {
        let check = |label: &str, p: Option<f64>| match p {
            Some(p) if (-1e-9..=1.0 + 1e-9).contains(&p) => Ok(p.clamp(0.0, 1.0)),
            Some(p) => bail!("the probability of '{label}' is {p}, not a number from 0 to 1"),
            None => bail!("the answer has no probability for '{label}'"),
        };
        if self.qtype != QuestionType::Noul {
            return self
                .labels
                .iter()
                .map(|l| check(l, answer.probabilities.get(l).copied()))
                .collect();
        }
        // The classifier answers w1*p / (w1*p + w0*(1-p)). Solve for p.
        let weighted = check("true", Some(noul(answer)?))?;
        let [w0, w1] = self.noul_weights;
        let (yes, no) = (w0 * weighted, w1 * (1.0 - weighted));
        let p = match w0 == w1 || yes + no <= 0.0 {
            true => weighted,
            false => yes / (yes + no),
        };
        Ok(vec![1.0 - p, p])
    }
}

fn noul(answer: &DecisionAnswer) -> Result<f64> {
    answer.noul.context("the answer has no noul probability")
}

fn expected_level(answer: &DecisionAnswer) -> Result<f64> {
    let level = answer.score.filter(|s| s.is_finite());
    level.context("the answer has no score")
}
