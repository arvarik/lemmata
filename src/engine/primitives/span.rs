//! `span`: find the labelled parts of a state, as runs of tokens or as whole turns.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{metric, round4};
use crate::datasource::DataItem;
use crate::model::direct::Token;

/// A turn has a label from this probability up.
const TURN_THRESHOLD: f64 = 0.5;

/// What a `span` question labels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Unit {
    /// Runs of tokens, as byte offsets into the state text.
    Token,
    /// The item's evidence units: the turns that `--trajectory-format` finds.
    Turn,
}

/// A `span` question. Its head reads every token of the state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpanQuestion {
    pub instructions: String,
    pub unit: Unit,
    pub labels: Vec<String>,
}

/// A labelled part of a state: a gold label, or a part of an answer.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Mark {
    /// The turn, when the unit is a turn.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub turn_id: Option<String>,
    /// Byte offsets `[start, end)` into the state text.
    pub start: usize,
    pub end: usize,
    pub label: String,
    /// The mean probability of the tokens' tags, or the turn's probability. A gold label has none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
}

/// The answer to a `span` question.
#[derive(Debug, Clone, Serialize)]
pub struct SpanAnswer {
    pub spans: Vec<Mark>,
    /// The lowest confidence of a span, and of the parts without a label that they have none.
    #[serde(serialize_with = "round4")]
    pub confidence: f64,
    /// Turns that no window read, so the answer says nothing about them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unread_turns: Vec<String>,
    /// With tokens: the byte offsets `[start, end)` of the text that no window read.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unread_spans: Vec<[usize; 2]>,
}

impl SpanQuestion {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.labels.is_empty() {
            return Err(
                "`labels` is empty. List the labels to find, such as [\"root_cause\"]".into(),
            );
        }
        super::distinct_names("labels", &self.labels)
    }

    /// What each output of the head stands for: the tags `O`, `B-x`, and `I-x` of a token, or the
    /// labels of a turn. train.py renders the same names, and the head's file has them.
    pub fn options(&self) -> Vec<String> {
        match self.unit {
            Unit::Turn => self.labels.clone(),
            Unit::Token => std::iter::once("O".to_string())
                .chain(
                    self.labels
                        .iter()
                        .flat_map(|l| [format!("B-{l}"), format!("I-{l}")]),
                )
                .collect(),
        }
    }

    /// Refuse an item without turns when the unit is a turn. An answer or a label for it would only
    /// seem to say that no turn has a label. Both name a turn by its id, so each id is there once.
    pub(super) fn check_turns(&self, item: &DataItem) -> Result<(), String> {
        if self.unit == Unit::Token {
            return Ok(());
        }
        if item.evidence_units.is_empty() {
            return Err("the item has no turns. Read trajectories with --trajectory-format, or give the item `evidence_units`".into());
        }
        let mut ids = BTreeSet::new();
        match item.evidence_units.iter().find(|u| !ids.insert(&u.id)) {
            Some(u) => Err(format!(
                "two turns of the item have the id '{}'. Give each turn an id of its own",
                u.id
            )),
            None => Ok(()),
        }
    }

    /// The spans that a gold label names: `[{"start", "end", "label"}]` with byte offsets into the
    /// state text, or `[{"turn_id", "label"}]`. An empty list says that there is none.
    pub fn gold(&self, label: &Value, item: &DataItem) -> Result<Vec<Mark>, String> {
        self.check_turns(item)?;
        let text = item.state_text();
        let form = match self.unit {
            Unit::Token => r#"[{"start": 14, "end": 42, "label": "..."}]"#,
            Unit::Turn => r#"[{"turn_id": "T07", "label": "..."}]"#,
        };
        let list = label
            .as_array()
            .ok_or_else(|| format!("{label} is not a list such as {form}"))?;
        let mut marks: Vec<Mark> = Vec::with_capacity(list.len());
        for entry in list {
            let name = entry["label"].as_str().unwrap_or_default();
            if !self.labels.iter().any(|l| l == name) {
                return Err(format!(
                    "{entry} has none of the labels {:?} as its `label`",
                    self.labels
                ));
            }
            let (turn_id, [start, end]) = match self.unit {
                Unit::Turn => {
                    let id = entry["turn_id"].as_str().unwrap_or_default();
                    let units = &item.evidence_units;
                    let unit = units.iter().find(|u| u.id == id).ok_or_else(|| {
                        let (first, last) = (&units[0].id, &units[units.len() - 1].id);
                        format!(
                            "{entry} names no turn of the item. Its turns are '{first}' to '{last}'"
                        )
                    })?;
                    let [start, end] = unit.char_span;
                    if start >= end.min(text.len()) {
                        return Err(format!(
                            "{entry} names a turn that has no text in the state, so the model cannot read it. Leave it out"
                        ));
                    }
                    (Some(unit.id.clone()), unit.char_span)
                }
                Unit::Token => (None, byte_span(entry, &text)?),
            };
            marks.push(Mark {
                turn_id,
                start,
                end,
                label: name.to_string(),
                confidence: None,
            });
        }
        marks.sort_by_key(|m| m.start);
        let overlap = marks.windows(2).find(|m| m[1].start < m[0].end);
        if let Some(two) = overlap.filter(|_| self.unit == Unit::Token) {
            return Err(format!(
                "the spans at {} and {} overlap, and a token has one label",
                two[0].start, two[1].start
            ));
        }
        Ok(marks)
    }

    /// The answer that the head's logits for each token of `item` give.
    pub(super) fn answer(&self, tokens: &[Token], item: &DataItem) -> SpanAnswer {
        match self.unit {
            Unit::Token => {
                let (spans, sure) = decode(tokens, &self.labels, &item.state_text());
                let confidence = spans
                    .iter()
                    .filter_map(|s| s.confidence)
                    .fold(sure, f64::min);
                SpanAnswer {
                    spans,
                    confidence,
                    unread_turns: Vec::new(),
                    unread_spans: unread(tokens),
                }
            }
            Unit::Turn => {
                let (mut spans, mut unread_turns) = (Vec::new(), Vec::new());
                let mut confidence = 1.0f64;
                for unit in &item.evidence_units {
                    let Some(logits) = turn_logits(tokens, unit.char_span) else {
                        unread_turns.push(unit.id.clone());
                        continue;
                    };
                    for (label, z) in self.labels.iter().zip(logits) {
                        let p = 1.0 / (1.0 + (-z).exp());
                        confidence = confidence.min(p.max(1.0 - p));
                        if p >= TURN_THRESHOLD {
                            spans.push(Mark {
                                turn_id: Some(unit.id.clone()),
                                start: unit.char_span[0],
                                end: unit.char_span[1],
                                label: label.clone(),
                                confidence: Some((p * 1e4).round() / 1e4),
                            });
                        }
                    }
                }
                SpanAnswer {
                    spans,
                    confidence,
                    unread_turns,
                    unread_spans: Vec::new(),
                }
            }
        }
    }

    /// F1, precision, and recall of the exact spans or turns over all items, and for tokens also
    /// the F1 of the characters that a predicted and a gold span of the same label share. An item
    /// is its predicted spans, its gold spans, and its text.
    pub(super) fn metrics(&self, items: &[(&[Mark], Vec<Mark>, String)]) -> Map<String, Value> {
        let key = |m: &Mark| (m.turn_id.clone(), m.start, m.end, m.label.clone());
        let [mut hits, mut predicted, mut gold] = [0; 3];
        let [mut shared, mut read, mut marked] = [0; 3];
        for (answer, truth, text) in items {
            let (a, t): (BTreeSet<_>, BTreeSet<_>) = (
                answer.iter().map(key).collect(),
                truth.iter().map(key).collect(),
            );
            hits += a.intersection(&t).count();
            predicted += a.len();
            gold += t.len();
            if self.unit == Unit::Turn {
                continue;
            }
            for label in &self.labels {
                let covers = |marks: &[Mark], at: usize| {
                    let mut own = marks.iter().filter(|m| m.label == *label);
                    own.any(|m| (m.start..m.end).contains(&at))
                };
                for (at, _) in text.char_indices() {
                    let (p, g) = (covers(answer, at), covers(truth, at));
                    shared += usize::from(p && g);
                    read += usize::from(p);
                    marked += usize::from(g);
                }
            }
        }
        let ratio = |n: usize, of: usize| metric((of > 0).then_some(n as f64 / of as f64));
        let name = match self.unit {
            Unit::Token => "exact",
            Unit::Turn => "turn",
        };
        let mut out = Map::new();
        out.insert(format!("{name}_f1"), ratio(2 * hits, predicted + gold));
        out.insert(format!("{name}_precision"), ratio(hits, predicted));
        out.insert(format!("{name}_recall"), ratio(hits, gold));
        if self.unit == Unit::Token {
            out.insert("char_overlap_f1".into(), ratio(2 * shared, read + marked));
        }
        out
    }
}

/// `start` and `end` of `entry` as a part of `text`, without the white space at its ends.
pub(super) fn byte_span(entry: &Value, text: &str) -> Result<[usize; 2], String> {
    let at = |key: &str| entry[key].as_u64().map(|n| n as usize);
    let (Some(start), Some(end)) = (at("start"), at("end")) else {
        return Err(format!("{entry} has no `start` and `end`"));
    };
    let part = text.get(start..end).map(|_| trimmed(text, [start, end]));
    part.filter(|[start, end]| start < end).ok_or_else(|| {
        format!(
            "{entry} names no text of the state, which has {} bytes. `start` and `end` are UTF-8 byte offsets, and `end` is after the last byte",
            text.len()
        )
    })
}

/// `[start, end)` of `text` without the white space at its ends, which is no part of a span.
fn trimmed(text: &str, [start, end]: [usize; 2]) -> [usize; 2] {
    let part = &text[start..end];
    let start = start + part.len() - part.trim_start().len();
    [start, start + part.trim().len()]
}

/// A turn's logits: the mean over its tokens. The head is linear, so this is the head's output for
/// the mean of their hidden states. `None` when no window read a token of the turn.
pub fn turn_logits(tokens: &[Token], span: [usize; 2]) -> Option<Vec<f64>> {
    let mut sum: Vec<f64> = Vec::new();
    let mut n = 0.0;
    for t in tokens.iter().filter(|t| !t.logits.is_empty()) {
        if t.span[0].max(span[0]) < t.span[1].min(span[1]) {
            sum.resize(t.logits.len(), 0.0);
            for (s, z) in sum.iter_mut().zip(&t.logits) {
                *s += f64::from(*z);
            }
            n += 1.0;
        }
    }
    (n > 0.0).then(|| sum.iter().map(|s| s / n).collect())
}

/// The parts of the text that no window read, as byte offsets.
pub(super) fn unread(tokens: &[Token]) -> Vec<[usize; 2]> {
    let runs = tokens.chunk_by(|a, b| a.logits.is_empty() == b.logits.is_empty());
    runs.filter(|run| run[0].logits.is_empty())
        .map(|run| [run[0].span[0], run[run.len() - 1].span[1]])
        .collect()
}

/// The spans of the most probable valid tags, and the lowest probability of an `O` that they have.
pub(super) fn decode(tokens: &[Token], labels: &[String], text: &str) -> (Vec<Mark>, f64) {
    let mut found: Vec<(Mark, Vec<f64>)> = Vec::new();
    let mut sure = 1.0f64;
    // A span never crosses a gap that no window read.
    for run in tokens.split(|t| t.logits.is_empty()) {
        for (token, (tag, p)) in run.iter().zip(best_tags(run)) {
            match (tag, found.last_mut()) {
                (0, _) => sure = sure.min(p),
                // An inside tag goes on with the span before it.
                (tag, Some((mark, ps))) if tag.is_multiple_of(2) => {
                    mark.end = token.span[1];
                    ps.push(p);
                }
                (tag, _) => {
                    let mark = Mark {
                        turn_id: None,
                        start: token.span[0],
                        end: token.span[1],
                        label: labels[(tag - 1) / 2].clone(),
                        confidence: None,
                    };
                    found.push((mark, vec![p]));
                }
            }
        }
    }
    let mut marks: Vec<Mark> = Vec::with_capacity(found.len());
    for (mut mark, ps) in found {
        // Some tokenizers cut inside a character, or put the space before a word into its token.
        while !text.is_char_boundary(mark.start) {
            mark.start -= 1;
        }
        while !text.is_char_boundary(mark.end) {
            mark.end += 1;
        }
        // Tokens that cut one character have the same bytes, and a byte has one label.
        let free = marks.last().map_or(0, |m| m.end);
        let start = mark.start.max(free).min(mark.end);
        [mark.start, mark.end] = trimmed(text, [start, mark.end]);
        if mark.start < mark.end {
            let p = ps.iter().sum::<f64>() / ps.len() as f64;
            mark.confidence = Some((p * 1e4).round() / 1e4);
            marks.push(mark);
        }
    }
    (marks, sure)
}

/// The most probable tags of a run of tokens in which `I-x` only follows `B-x` or `I-x` (Viterbi),
/// each with its probability. Tag 0 is `O`, and label `i` has `B` at `2i + 1` and `I` at `2i + 2`.
fn best_tags(run: &[Token]) -> Vec<(usize, f64)> {
    let scores: Vec<Vec<f64>> = run
        .iter()
        .map(|t| {
            let top = t.logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let z = t.logits.iter().map(|z| f64::from(z - top));
            let total = z.clone().map(f64::exp).sum::<f64>().ln();
            z.map(|z| z - total).collect()
        })
        .collect();
    let Some(first) = scores.first() else {
        return Vec::new();
    };
    let inside = |tag: usize| tag > 0 && tag.is_multiple_of(2);
    let argmax = |z: &[f64]| (1..z.len()).fold(0, |b, t| if z[t] > z[b] { t } else { b });
    // The best score of a sequence that ends in each tag, and the tag before it.
    let start = |(tag, z): (usize, &f64)| if inside(tag) { f64::NEG_INFINITY } else { *z };
    let mut best: Vec<f64> = first.iter().enumerate().map(start).collect();
    let mut back: Vec<Vec<usize>> = Vec::with_capacity(run.len());
    for row in &scores[1..] {
        let top = argmax(&best);
        let before: Vec<usize> = (0..row.len())
            .map(|tag| match inside(tag) {
                false => top,
                true if best[tag] > best[tag - 1] => tag,
                true => tag - 1,
            })
            .collect();
        best = before.iter().zip(row).map(|(&b, z)| best[b] + z).collect();
        back.push(before);
    }
    let mut tags = vec![argmax(&best)];
    for before in back.iter().rev() {
        tags.push(before[tags[tags.len() - 1]]);
    }
    tags.reverse();
    let probabilities = tags.iter().zip(&scores).map(|(&t, z)| z[t].exp());
    tags.iter().copied().zip(probabilities).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn question(unit: &str, labels: &[&str]) -> SpanQuestion {
        serde_json::from_value(json!({"instructions": "Find", "unit": unit, "labels": labels}))
            .unwrap()
    }

    fn item(text: &str) -> DataItem {
        let row = json!({"id": "s1", "state": text, "source_uri": "t", "evidence_units": [
            {"id": "T01", "char_span": [0, 4]}, {"id": "T02", "char_span": [4, 9]}]});
        serde_json::from_value(row).unwrap()
    }

    /// The words of `text`, each with the space before it, as a byte-level tokenizer cuts them, and
    /// with logits that favour `tags`.
    fn tokens(text: &str, tags: &[usize], outputs: usize) -> Vec<Token> {
        let ends = text.match_indices(' ').map(|(i, _)| i);
        let ends: Vec<usize> = ends.chain([text.len()]).collect();
        let starts = std::iter::once(0).chain(ends.iter().copied());
        let spans = starts.zip(ends.iter().copied());
        spans
            .zip(tags)
            .map(|((start, end), &tag)| Token {
                span: [start, end],
                logits: (0..outputs)
                    .map(|t| if t == tag { 4.0 } else { 0.0 })
                    .collect(),
            })
            .collect()
    }

    #[test]
    fn spans_keep_byte_offsets_next_to_accents_and_emoji() {
        let text = "Écrivez à Zoé Müller 🙂 à São Paulo";
        let q = question("token", &["person", "place"]);
        assert_eq!(
            q.options(),
            ["O", "B-person", "I-person", "B-place", "I-place"]
        );
        let read = tokens(text, &[0, 0, 1, 2, 0, 0, 3, 4], 5);
        let got = q.answer(&read, &item(text));
        let parts: Vec<(&str, &str)> = got
            .spans
            .iter()
            .map(|m| (&text[m.start..m.end], m.label.as_str()))
            .collect();
        assert_eq!(parts, [("Zoé Müller", "person"), ("São Paulo", "place")]);
        let sure = 4f64.exp() / (4f64.exp() + 4.0);
        assert!((got.confidence - sure).abs() < 1e-4, "{}", got.confidence);
        for mark in &got.spans {
            assert!((mark.confidence.unwrap() - sure).abs() < 1e-4, "{mark:?}");
        }

        // The same spans as a gold label give a perfect score, also with a space around one, and one
        // shorter span does not.
        let label = json!([
            {"start": got.spans[0].start - 1, "end": got.spans[0].end + 1, "label": "person"},
            {"start": got.spans[1].start, "end": got.spans[1].end, "label": "place"},
        ]);
        let gold = q.gold(&label, &item(text)).unwrap();
        let score = |answer: &[Mark]| q.metrics(&[(answer, gold.clone(), text.to_string())]);
        assert_eq!(score(&got.spans)["exact_f1"], 1.0);
        assert_eq!(score(&got.spans)["char_overlap_f1"], 1.0);
        let mut short = got.spans.clone();
        short[0].end = short[0].start + "Zoé".len();
        assert_eq!(score(&short)["exact_f1"], 0.5);
        // 3 + 9 of the 12 predicted and 19 gold characters are shared. Bytes would count 26 of 33.
        let want = 2.0 * 12.0 / (12.0 + 19.0);
        let overlap = score(&short)["char_overlap_f1"].as_f64().unwrap();
        assert!((overlap - want).abs() < 1e-4, "{overlap} != {want}");
    }

    #[test]
    fn decoding_gives_only_valid_tags_and_stops_at_unread_text() {
        // The best single tags are O, I-a, I-b. Valid ones start a span, and never change its label.
        let row = |z: [f32; 5]| Token {
            span: [0, 1],
            logits: z.to_vec(),
        };
        let run = [
            row([3.0, 0.0, 0.0, 0.0, 0.0]),
            row([0.0, 2.0, 3.0, 0.0, 0.0]),
            row([0.0, 0.0, 1.0, 0.0, 3.0]),
        ];
        let tags: Vec<usize> = best_tags(&run).iter().map(|t| t.0).collect();
        // B-a I-a scores 2 + 1, and O B-b would score 0 + 0, so the span keeps the label a.
        assert_eq!(tags, [0, 1, 2]);

        let text = "aa bb cc";
        let labels = ["a".to_string()];
        let read = tokens(text, &[1, 2, 2], 3);
        assert_eq!(decode(&read, &labels, text).0.len(), 1);
        // As in training, the rest of a span begins again after text that no window read, also where
        // the best tag would go on with it.
        let mut read = tokens(text, &[1, 2, 2], 3);
        read[1].logits.clear();
        read[2].logits[1] = 2.0;
        let spans: Vec<[usize; 2]> = decode(&read, &labels, text)
            .0
            .iter()
            .map(|m| [m.start, m.end])
            .collect();
        assert_eq!(spans, [[0, 2], [6, 8]], "the unread word is in no span");
        assert_eq!(unread(&read), [[2, 5]]);

        // Tokens that cut one character have the same bytes, and a byte has one label.
        let cut = |tag: usize| Token {
            span: [0, 4],
            logits: (0..5).map(|t| f32::from(t == tag)).collect(),
        };
        let labels = ["a".to_string(), "b".to_string()];
        let (spans, _) = decode(&[cut(1), cut(3)], &labels, "🙂");
        let spans: Vec<_> = spans.iter().map(|m| (m.start, m.end, &*m.label)).collect();
        assert_eq!(spans, [(0, 4, "a")]);
    }

    #[test]
    fn turns_take_the_mean_of_their_tokens() {
        let q = question("turn", &["cause"]);
        let token = |start: usize, z: Option<f32>| Token {
            span: [start, start + 2],
            logits: z.into_iter().collect(),
        };
        let read = [
            token(0, Some(1.0)),
            token(2, Some(-2.0)),
            token(4, Some(3.0)),
        ];
        assert_eq!(turn_logits(&read, [0, 4]), Some(vec![-0.5]));
        let got = q.answer(&read, &item("abcdefghi"));
        assert_eq!(got.spans.len(), 1);
        assert_eq!(got.spans[0].turn_id.as_deref(), Some("T02"));
        // T01 is the less sure one: without the label at the logit -0.5.
        let sure = 1.0 / (1.0 + (-0.5f64).exp());
        assert!((got.confidence - sure).abs() < 1e-9, "{}", got.confidence);
        let unread = q.answer(&[token(0, Some(1.0)), token(4, None)], &item("abcdefghi"));
        assert_eq!(unread.unread_turns, ["T02"]);

        let gold = q.gold(
            &json!([{"turn_id": "T01", "label": "cause"}]),
            &item("abcdefghi"),
        );
        let got = q.metrics(&[(&got.spans, gold.unwrap(), "abcdefghi".into())]);
        assert_eq!(got["turn_f1"], 0.0);
        assert!(q.metrics(&[])["turn_f1"].is_null(), "no label, no score");
    }

    #[test]
    fn a_wrong_gold_label_says_what_to_fix() {
        let (token, turn) = (question("token", &["pii"]), question("turn", &["cause"]));
        for (q, label, why) in [
            (&token, json!("pii"), "is not a list such as"),
            (
                &token,
                json!([{"start": 0, "end": 1, "label": "x"}]),
                "none of the labels",
            ),
            (
                &token,
                json!([{"start": 0, "label": "pii"}]),
                "has no `start` and `end`",
            ),
            (
                &token,
                json!([{"start": 0, "end": 1, "label": "pii"}]),
                "UTF-8 byte offsets",
            ),
            (
                &token,
                json!([{"start": 5, "end": 6, "label": "pii"}]),
                "names no text",
            ),
            (
                &token,
                json!([{"start": 0, "end": 3, "label": "pii"}, {"start": 2, "end": 5, "label": "pii"}]),
                "overlap",
            ),
            (
                &turn,
                json!([{"turn_id": "T09", "label": "cause"}]),
                "Its turns are 'T01' to 'T02'",
            ),
        ] {
            let err = q.gold(&label, &item("été chaud")).unwrap_err();
            assert!(err.contains(why), "{label}: {err}");
        }
        // A label names one turn that has text. "No turn is the cause" says nothing about an item
        // without turns.
        let cause = json!([{"turn_id": "T02", "label": "cause"}]);
        for (label, turns, why) in [
            (json!([]), json!([]), "--trajectory-format"),
            (
                json!([]),
                json!([{"id": "T02", "char_span": [0, 4]}, {"id": "T02", "char_span": [4, 9]}]),
                "two turns of the item have the id 'T02'",
            ),
            (
                cause.clone(),
                json!([{"id": "T02", "char_span": [3, 3]}]),
                "has no text",
            ),
            (
                cause,
                json!([{"id": "T02", "char_span": [30, 39]}]),
                "has no text",
            ),
        ] {
            let mut item = item("été chaud");
            item.evidence_units = serde_json::from_value(turns).unwrap();
            let err = turn.gold(&label, &item).unwrap_err();
            assert!(err.contains(why), "{err}");
        }
    }
}
