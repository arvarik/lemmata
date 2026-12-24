//! Answers as `LayaClassifier` serves them, from raw logits.

use lemmata::engine::{ClassifierConfig, probe_labels};
use lemmata::model::{DecisionAnswer, Question, QuestionType};

/// The answer to `question` at temperature `t`, with the cost weights of `cfg`. With
/// `cfg.multi_label`, a choice is the set of labels whose sigmoid reaches the threshold.
pub fn serve(
    cfg: &ClassifierConfig,
    qid: &str,
    question: &Question,
    logits: &[f64],
    t: f64,
) -> DecisionAnswer {
    let round4 = |x: f64| (x * 1e4).round() / 1e4;
    let labels = probe_labels(question);
    let weight = |key: &str| cfg.cost_weights.get(key).copied();
    let exp: Vec<f64> = logits.iter().map(|z| (z / t).exp()).collect();
    let sum: f64 = exp.iter().sum();
    let mut p: Vec<f64> = exp.iter().map(|e| e / sum).collect();
    let first_best = |value: &dyn Fn(usize) -> f64| {
        (0..logits.len()).fold(0, |b, i| if value(i) > value(b) { i } else { b })
    };
    let (mut choice, mut selected_labels, mut score, mut noul) = (None, None, None, None);
    match question.qtype {
        QuestionType::Choice if cfg.multi_label => {
            p = exp.iter().map(|e| e / (1.0 + e)).collect();
            let best = first_best(&|i| p[i]);
            let picked = |i: &usize| p[*i] >= cfg.multi_label_threshold;
            let mut set: Vec<usize> = (0..p.len()).filter(picked).collect();
            if set.is_empty() {
                set.push(best);
            }
            choice = Some(labels[best].clone());
            selected_labels = Some(set.iter().map(|&i| labels[i].clone()).collect());
        }
        QuestionType::Choice => {
            let best = first_best(&|i| p[i] * weight(&labels[i]).unwrap_or(1.0));
            choice = Some(labels[best].clone());
        }
        QuestionType::Score => {
            score = Some(round4((0..p.len()).map(|i| i as f64 * p[i]).sum()));
        }
        QuestionType::Noul => {
            let yes = p[1] * weight("true").or_else(|| weight(qid)).unwrap_or(1.0);
            let no = p[0] * weight("false").unwrap_or(1.0);
            p = vec![no / (yes + no), yes / (yes + no)];
            noul = Some(round4(p[1]));
        }
    }
    DecisionAnswer {
        qtype: question.qtype,
        choice,
        selected_labels,
        score,
        noul,
        confidence: 0.0,
        probabilities: labels.into_iter().zip(p.into_iter().map(round4)).collect(),
        act_probability: None,
        logits: Some(logits.to_vec()),
        evidence: None,
        ..Default::default()
    }
}
