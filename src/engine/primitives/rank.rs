//! `rank`: order an item's candidates by how well each fits its state.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::{metric, round4};
use crate::datasource::DataItem;

/// The cutoffs of `ndcg@k` and `recall@k`.
const CUTOFFS: [usize; 4] = [1, 3, 5, 10];

/// A `rank` question. Its head gives one logit per (state, candidate) pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RankQuestion {
    pub instructions: String,
    /// The field of an item's `metadata` that lists its candidates. The model reads them only as
    /// candidates, so they are not a part of the state.
    #[serde(default = "default_field")]
    pub candidates_field: String,
    /// How many candidates an answer lists. Without it, all.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<usize>,
}

fn default_field() -> String {
    "candidates".into()
}

impl RankQuestion {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.candidates_field.trim().is_empty() {
            return Err("`candidates_field` is empty. Name the `metadata` field that lists the candidates, such as \"candidates\"".into());
        }
        if self.top_k == Some(0) {
            return Err("`top_k` is 0, so an answer would list no candidate. Set it to 1 or more, or leave it out to list all".into());
        }
        Ok(())
    }

    /// The candidates of `item`: a list of `{"id": ..., "text": ...}` objects or of plain strings.
    /// An object without a `text` alone, such as `{"id", "name", "description"}`, is read as JSON.
    pub fn candidates(&self, item: &DataItem) -> Result<Vec<Candidate>, String> {
        let field = &self.candidates_field;
        let list = item.metadata.get(field).and_then(Value::as_array);
        let Some(list) = list.filter(|l| !l.is_empty()) else {
            return Err(format!(
                "it has no candidates. Give them as a list in `metadata.{field}`: {{\"state\": \"...\", \"metadata\": {{\"{field}\": [{{\"id\": \"a\", \"text\": \"...\"}}]}}}}. `lemmata dataset import --meta-cols {field}` moves a column there"
            ));
        };
        let mut out: Vec<Candidate> = Vec::with_capacity(list.len());
        for entry in list {
            let id = match entry {
                Value::Object(c) => c.get("id").and_then(id_text),
                other => id_text(other),
            };
            let Some(id) = id else {
                return Err(format!(
                    "candidate {} in `metadata.{field}` has no `id`",
                    out.len() + 1
                ));
            };
            if out.iter().any(|c| c.id == id) {
                return Err(format!(
                    "two candidates in `metadata.{field}` have the id '{id}'"
                ));
            }
            let text = match entry {
                Value::Object(c) if c.len() > 1 => {
                    let mut rest = c.clone();
                    rest.shift_remove("id");
                    DataItem::state_to_text(&Value::Object(rest)).into_owned()
                }
                _ => id.clone(),
            };
            out.push(Candidate { id, text });
        }
        Ok(out)
    }

    /// The answer for candidates with these `logits`, the best first (a tie keeps their order). The
    /// model read only a part of those at `cut`.
    pub(super) fn answer(
        &self,
        candidates: Vec<Candidate>,
        logits: &[f64],
        cut: &[usize],
    ) -> RankAnswer {
        let cut_candidates = cut.iter().map(|&i| candidates[i].id.clone()).collect();
        let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let total: f64 = logits.iter().map(|z| (z - top).exp()).sum();
        let mut ranking: Vec<Ranked> = candidates
            .into_iter()
            .zip(logits)
            .map(|(c, z)| Ranked {
                id: c.id,
                probability: (z - top).exp() / total,
                logit: *z,
            })
            .collect();
        ranking.sort_by(|a, b| b.logit.total_cmp(&a.logit));
        RankAnswer {
            ranking,
            cut_candidates,
        }
    }
}

/// An id is text. JSON may hold it as a number.
fn id_text(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// One candidate, and the text that the model reads with the state.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Candidate {
    pub id: String,
    pub text: String,
}

/// Each candidate's relevance from a label: the one right id, a list of ids with the best first, or
/// a grade per id. A candidate that the label leaves out has relevance 0.
pub fn relevance(label: &Value, candidates: &[Candidate]) -> Result<Vec<f64>, String> {
    let grades: Vec<(String, f64)> = match label {
        Value::Object(grades) => grades
            .iter()
            .map(|(id, grade)| match grade.as_f64() {
                Some(g) if g.is_finite() && g >= 0.0 => Ok((id.clone(), g)),
                _ => Err(format!(
                    "the grade of '{id}' is {grade}, and a grade is a number from 0 up"
                )),
            })
            .collect::<Result<_, _>>()?,
        Value::Array(ids) => ids
            .iter()
            .enumerate()
            .map(|(i, id)| Some((id_text(id)?, (ids.len() - i) as f64)))
            .collect::<Option<_>>()
            .ok_or_else(|| format!("{label} is not a list of candidate ids"))?,
        id => vec![(
            id_text(id).ok_or_else(|| format!("{label} is not a candidate id"))?,
            1.0,
        )],
    };
    let mut out = vec![0.0; candidates.len()];
    for (id, grade) in grades {
        let at = candidates
            .iter()
            .position(|c| c.id == id)
            .ok_or_else(|| format!("the label names '{id}', which is not one of the candidates"))?;
        if out[at] > 0.0 {
            return Err(format!("the label names '{id}' twice"));
        }
        out[at] = grade;
    }
    if out.iter().all(|&g| g == 0.0) {
        return Err("the label gives no candidate a grade above 0".into());
    }
    Ok(out)
}

/// A candidate in an answer.
#[derive(Debug, Clone, Serialize)]
pub struct Ranked {
    pub id: String,
    /// Softmax over all of the item's candidates.
    #[serde(serialize_with = "round4")]
    pub probability: f64,
    #[serde(serialize_with = "round4")]
    pub logit: f64,
}

/// The answer to a `rank` question: the candidates, the best first.
#[derive(Debug, Clone, Serialize)]
pub struct RankAnswer {
    pub ranking: Vec<Ranked>,
    /// The candidates with more text than half of a window, of which the model read only the start.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cut_candidates: Vec<String>,
}

impl RankAnswer {
    /// The relevance that `label` gives each candidate, in the order of the answer. Of candidates
    /// with equal logits, the best one comes last: the model does not tell them apart, and the
    /// order of the data file must not do that for it.
    pub(super) fn gains(
        &self,
        label: &Value,
        candidates: &[Candidate],
    ) -> Result<Vec<f64>, String> {
        let gains = relevance(label, candidates)?;
        if self.ranking.len() != candidates.len() {
            return Err(format!(
                "the answer lists {} of the {} candidates, and the metrics need them all",
                self.ranking.len(),
                candidates.len()
            ));
        }
        let scored = self.ranking.iter().filter_map(|r| {
            let at = candidates.iter().position(|c| c.id == r.id)?;
            Some((r.logit, gains[at]))
        });
        let mut scored: Vec<(f64, f64)> = scored.collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.total_cmp(&b.1)));
        Ok(scored.into_iter().map(|(_, gain)| gain).collect())
    }
}

/// NDCG@k and Recall@k at 1, 3, 5, and 10, MRR, and MAP, each the mean over the items. An item is
/// the relevance of its candidates in the order of the answer. The gain of a grade is the grade
/// itself, as in the training target, and a grade above 0 counts as relevant. When all candidates
/// have one grade, or there is one candidate, every order is right. The means leave such an item
/// out, and `left_out` counts it.
pub(super) fn metrics(all: &[Vec<f64>]) -> Map<String, Value> {
    let tells = |gains: &&Vec<f64>| gains.iter().any(|g| *g != gains[0]);
    let items: Vec<&Vec<f64>> = all.iter().filter(tells).collect();
    let mean = |f: &dyn Fn(&[f64]) -> f64| {
        let sum: f64 = items.iter().map(|gains| f(gains)).sum();
        metric((!items.is_empty()).then_some(sum / items.len() as f64))
    };
    let dcg = |gains: &[f64], k: usize| -> f64 {
        let top = gains.iter().take(k).enumerate();
        top.map(|(i, g)| g / (i as f64 + 2.0).log2()).sum()
    };
    let relevant = |gains: &[f64]| gains.iter().filter(|&&g| g > 0.0).count() as f64;
    let mut out = Map::new();
    if items.len() < all.len() {
        out.insert("left_out".into(), (all.len() - items.len()).into());
    }
    for k in CUTOFFS {
        let ndcg = mean(&|gains| {
            let mut ideal = gains.to_vec();
            ideal.sort_by(|a, b| b.total_cmp(a));
            dcg(gains, k) / dcg(&ideal, k)
        });
        out.insert(format!("ndcg@{k}"), ndcg);
    }
    for k in CUTOFFS {
        let recall = mean(&|gains| relevant(&gains[..k.min(gains.len())]) / relevant(gains));
        out.insert(format!("recall@{k}"), recall);
    }
    let hits = |gains: &[f64]| -> Vec<usize> {
        let ranks = gains.iter().enumerate();
        ranks
            .filter(|(_, g)| **g > 0.0)
            .map(|(i, _)| i + 1)
            .collect()
    };
    out.insert("mrr".into(), mean(&|gains| 1.0 / hits(gains)[0] as f64));
    out.insert(
        "map".into(),
        mean(&|gains| {
            let hits = hits(gains);
            let precision = |(n, rank): (usize, &usize)| (n + 1) as f64 / *rank as f64;
            hits.iter().enumerate().map(precision).sum::<f64>() / hits.len() as f64
        }),
    );
    out
}

/// What train.py reads of an item: its candidates' ids and texts, and their relevance.
pub(super) fn training_row(candidates: &[Candidate], relevance: &[f64]) -> (Value, Value) {
    let grades = candidates.iter().zip(relevance);
    let grades: Map<String, Value> = grades.map(|(c, g)| (c.id.clone(), json!(g))).collect();
    (json!(candidates), Value::Object(grades))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn question() -> RankQuestion {
        serde_json::from_value(json!({"instructions": "Rank the tools", "top_k": 2})).unwrap()
    }

    fn item(candidates: Value) -> DataItem {
        let row = json!({"id": "r1", "state": "s", "source_uri": "t",
                         "metadata": {"candidates": candidates}});
        serde_json::from_value(row).unwrap()
    }

    #[test]
    fn candidates_and_every_label_format() {
        let q = question();
        let read = q
            .candidates(&item(json!([
                {"id": "a", "text": "Search the web"},
                {"id": 7, "name": "mail", "about": "Send mail"},
                "plain",
            ])))
            .unwrap();
        let texts: Vec<&str> = read.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(
            texts,
            [
                "Search the web",
                r#"{"name":"mail","about":"Send mail"}"#,
                "plain"
            ]
        );
        let gains = |label: Value| relevance(&label, &read);
        assert_eq!(gains(json!("7")).unwrap(), [0.0, 1.0, 0.0]);
        assert_eq!(gains(json!(["plain", "a"])).unwrap(), [1.0, 0.0, 2.0]);
        assert_eq!(
            gains(json!({"a": 2, "7": 1, "plain": 0})).unwrap(),
            [2.0, 1.0, 0.0]
        );
        for (label, why) in [
            (json!("b"), "'b', which is not one of the candidates"),
            (json!({"a": -1}), "a grade is a number from 0 up"),
            (json!({"a": 0}), "no candidate a grade above 0"),
            (json!([]), "no candidate a grade above 0"),
            (json!(["a", "plain", "a"]), "names 'a' twice"),
            (json!(true), "is not a candidate id"),
        ] {
            let err = gains(label).unwrap_err();
            assert!(err.contains(why), "{err}");
        }
        for (candidates, why) in [
            (json!([]), "`lemmata dataset import --meta-cols candidates`"),
            (json!([{"text": "no id"}]), "candidate 1"),
            (json!(["a", "a"]), "have the id 'a'"),
        ] {
            let err = q.candidates(&item(candidates)).unwrap_err();
            assert!(err.contains(why), "{err}");
        }
    }

    #[test]
    fn metrics_match_hand_counts() {
        // Item 1: grades 0, 2, 1 in answer order. Item 2: the one right candidate first.
        let got = metrics(&[vec![0.0, 2.0, 1.0], vec![1.0, 0.0]]);
        let dcg = 2.0 / 3f64.log2() + 1.0 / 4f64.log2();
        let ideal = 2.0 + 1.0 / 3f64.log2();
        for (name, want) in [
            ("ndcg@1", (0.0 + 1.0) / 2.0),
            ("ndcg@3", (dcg / ideal + 1.0) / 2.0),
            ("ndcg@10", (dcg / ideal + 1.0) / 2.0),
            ("recall@1", (0.0 + 1.0) / 2.0),
            ("recall@3", 1.0),
            ("mrr", (1.0 / 2.0 + 1.0) / 2.0),
            ("map", ((1.0 / 2.0 + 2.0 / 3.0) / 2.0 + 1.0) / 2.0),
        ] {
            let value = got[name].as_f64().unwrap();
            assert!((value - want).abs() < 1e-4, "{name}: {value} != {want}");
        }
        assert!(metrics(&[]).values().all(Value::is_null));

        // Every order of an item with one candidate, or with one grade, is right.
        let one_order = metrics(&[vec![1.0], vec![2.0, 2.0], vec![0.0, 1.0]]);
        assert_eq!(one_order["left_out"], 2);
        assert_eq!(one_order["mrr"], 0.5);
    }

    #[test]
    fn equal_logits_score_the_same_in_every_order_of_the_file() {
        let q = question();
        let listed = |ids: [&str; 3]| q.candidates(&item(json!(ids))).unwrap();
        for ids in [["a", "b", "c"], ["c", "b", "a"]] {
            let answer = q.answer(listed(ids), &[0.5, 0.5, 0.5], &[1]);
            assert_eq!(answer.cut_candidates, ["b"]);
            let order: Vec<&str> = answer.ranking.iter().map(|r| r.id.as_str()).collect();
            assert_eq!(order, ids, "a tie keeps the order of the file");
            // The model does not tell them apart, so the right one counts as the last.
            let gains = answer.gains(&json!("a"), &listed(ids)).unwrap();
            assert_eq!(gains, [0.0, 0.0, 1.0], "{ids:?}");
        }
    }
}
