//! `extract`: fill a record from a state. It has no head of its own. An `enum` field is a `choice`
//! question, a `bool` field is a `noul` question, and a `span` field is a `span` question of tokens
//! with one label. A field can be absent: a `span` field then has no span, and a second `noul`
//! question of each other field says so.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokenizers::utils::SysRegex;

use super::span::{Mark, SpanQuestion, Unit, byte_span, decode, unread};
use super::{Entry, Primitive, distinct_names, metric, round4};
use crate::engine::metrics::parse_noul_ground_truth;
use crate::model::direct::Token;
use crate::model::{DecisionAnswer, Question};

/// An `extract` question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtractQuestion {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    pub fields: BTreeMap<String, Field>,
}

/// What a field of the record holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum Field {
    /// One of a few names.
    Enum { options: Vec<String> },
    /// Yes or no.
    Bool {},
    /// A part of the text. The model's text counts only when `pattern` finds a match in it and it
    /// reads as `value_type`.
    Span {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pattern: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        value_type: Option<ValueType>,
    },
}

/// What the text of a `span` field must read as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ValueType {
    /// A decimal number, with or without commas between thousands. The record holds the number.
    Number,
}

/// The answer to an `extract` question.
#[derive(Debug, Clone, Serialize)]
pub struct ExtractAnswer {
    /// Each field's value. `null` says that the state does not have it.
    pub record: Map<String, Value>,
    pub fields: BTreeMap<String, FieldAnswer>,
    /// The lowest confidence of a field.
    #[serde(serialize_with = "round4")]
    pub confidence: f64,
    /// The text that no window read for the `span` fields, as byte offsets `[start, end)`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unread_spans: Vec<[usize; 2]>,
}

/// How sure the model is of a field, and where it read it.
#[derive(Debug, Clone, Serialize)]
pub struct FieldAnswer {
    #[serde(serialize_with = "round4")]
    pub confidence: f64,
    /// Byte offsets `[start, end)` of a `span` field's value in the state text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub char_span: Option<[usize; 2]>,
    /// The text that the model chose for a `span` field, when `pattern` or `value_type` refused it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejected: Option<String>,
}

/// The question that says whether field `name` of question `id` is absent.
fn absent_id(id: &str, name: &str) -> String {
    format!("{id}.{name}.null")
}

impl ExtractQuestion {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.fields.is_empty() {
            return Err(
                "`fields` is empty. Name at least one, such as {\"invoice_id\": {\"kind\": \"span\"}}"
                    .into(),
            );
        }
        for (name, field) in &self.fields {
            let wrong = |why: String| Err(format!("field '{name}': {why}"));
            if name.trim().is_empty() {
                return wrong("its name is empty".into());
            }
            match field {
                Field::Enum { options } => {
                    if options.len() < 2 {
                        return wrong(format!(
                            "`options` has {}, and an enum needs 2 or more",
                            options.len()
                        ));
                    }
                    if let Some(o) = options.iter().find(|o| o.contains(':')) {
                        return wrong(format!(
                            "the option '{o}' has a ':', which starts a description in a choice. Leave it out"
                        ));
                    }
                    distinct_names("options", options)
                        .map_err(|e| format!("field '{name}': {e}"))?;
                }
                Field::Bool {} => {}
                Field::Span { pattern, .. } => {
                    if let Some(p) = pattern
                        && let Err(e) = SysRegex::new(p)
                    {
                        return wrong(format!("`pattern` {p:?} is not a regular expression: {e}"));
                    }
                }
            }
        }
        Ok(())
    }

    /// The heads that fill the record, by id: `<question>.<field>`, and `<question>.<field>.null`
    /// for whether an enum or a yes-or-no field is absent.
    pub(super) fn heads(&self, id: &str) -> Vec<(String, Entry)> {
        let mut heads = Vec::new();
        for (name, field) in &self.fields {
            let head = format!("{id}.{name}");
            let ask = format!("The value of {name}");
            let value = match field {
                Field::Enum { options } => Entry::Plain(Question::new_choice(ask, options.clone())),
                Field::Bool {} => Entry::Plain(Question::new_noul(ask)),
                Field::Span { .. } => {
                    let span = SpanQuestion {
                        instructions: ask,
                        unit: Unit::Token,
                        labels: vec![name.clone()],
                    };
                    heads.push((head, Entry::Primitive(Primitive::Span(span))));
                    continue;
                }
            };
            let absent = Question::new_noul(format!("The text does not give {name}"));
            heads.push((head, value));
            heads.push((absent_id(id, name), Entry::Plain(absent)));
        }
        heads
    }

    /// A label as a record with every field, in the form of an answer's. A field that the label
    /// leaves out is absent.
    pub(super) fn gold(&self, label: &Value, text: &str) -> Result<Map<String, Value>, String> {
        let record = label.as_object().ok_or_else(|| {
            format!("{label} is not an object with a value, or null, for each field")
        })?;
        if let Some(name) = record.keys().find(|name| !self.fields.contains_key(*name)) {
            return Err(format!(
                "'{name}' is not one of the question's fields, which are {:?}",
                self.fields.keys().collect::<Vec<_>>()
            ));
        }
        let mut gold = Map::new();
        for (name, field) in &self.fields {
            let value = match record.get(name).filter(|v| !v.is_null()) {
                None => Value::Null,
                Some(v) => field
                    .gold(v, text)
                    .map_err(|e| format!("field '{name}': {e}"))?,
            };
            gold.insert(name.clone(), value);
        }
        Ok(gold)
    }

    /// A label as the labels of the heads of question `id`, for training.
    pub(super) fn head_labels(
        &self,
        id: &str,
        label: &Value,
        text: &str,
    ) -> Result<Vec<(String, Value)>, String> {
        let gold = self.gold(label, text)?;
        let mut labels = Vec::new();
        for (name, field) in &self.fields {
            let head = format!("{id}.{name}");
            let value = &gold[name];
            if matches!(field, Field::Span { .. }) {
                let spans = match label.get(name).filter(|v| !v.is_null()) {
                    None => json!([]),
                    Some(v) => {
                        let [start, end] =
                            place(v, text).map_err(|e| format!("field '{name}': {e}"))?;
                        json!([{"start": start, "end": end, "label": name}])
                    }
                };
                labels.push((head, spans));
                continue;
            }
            labels.push((absent_id(id, name), value.is_null().into()));
            if !value.is_null() {
                labels.push((head, value.clone()));
            }
        }
        Ok(labels)
    }

    /// The record that the heads of question `id` give for `text`: `answers` of the `choice` and
    /// `noul` questions, and `tokens` of each `span` field.
    pub(super) fn answer(
        &self,
        id: &str,
        answers: &BTreeMap<String, DecisionAnswer>,
        tokens: &BTreeMap<String, Vec<Token>>,
        text: &str,
    ) -> Result<ExtractAnswer, String> {
        let mut record = Map::new();
        let mut fields = BTreeMap::new();
        for (name, field) in &self.fields {
            let head = format!("{id}.{name}");
            let (value, answer) = match field {
                Field::Span { .. } => {
                    let read = tokens
                        .get(&head)
                        .ok_or_else(|| format!("the head '{head}' gave no answer"))?;
                    field.span_answer(decode(read, std::slice::from_ref(name), text), text)
                }
                _ => {
                    let part = |id: &str| match answers.get(id) {
                        None => Err(format!("the head '{id}' gave no answer")),
                        Some(a) if a.probabilities.values().any(|p| p.is_nan()) => Err(format!(
                            "the model gives NaN for '{id}'. Its weights are damaged: copy its artifacts again, or train it again"
                        )),
                        Some(answer) => Ok(answer),
                    };
                    let absent = part(&absent_id(id, name))?.noul.unwrap_or(0.0);
                    let given = part(&head)?;
                    let options = given.probabilities.iter();
                    let top = options.max_by(|a, b| a.1.total_cmp(b.1));
                    let (value, sure) = match (field, given.noul, top) {
                        (Field::Bool {}, Some(p), _) => (json!(p >= 0.5), p.max(1.0 - p)),
                        (Field::Enum { .. }, _, Some((option, &p))) => (json!(option), p),
                        _ => return Err(format!("the head '{head}' gave no answer")),
                    };
                    let (value, confidence) = match absent >= 0.5 {
                        true => (Value::Null, absent),
                        false => (value, sure.min(1.0 - absent)),
                    };
                    let answer = FieldAnswer {
                        confidence,
                        char_span: None,
                        rejected: None,
                    };
                    (value, answer)
                }
            };
            record.insert(name.clone(), value);
            fields.insert(name.clone(), answer);
        }
        let confidence = fields.values().map(|f| f.confidence).fold(1.0, f64::min);
        Ok(ExtractAnswer {
            record,
            fields,
            confidence,
            // The fields share the windows of one text.
            unread_spans: tokens.values().next().map_or(Vec::new(), |t| unread(t)),
        })
    }

    /// The share of items whose field is exactly right, for each field and for all fields at once,
    /// and the F1 of finding the absent fields. An item is its answer and its gold record.
    pub(super) fn metrics(
        &self,
        items: &[(&ExtractAnswer, Map<String, Value>)],
    ) -> Map<String, Value> {
        let share =
            |right: usize| metric((!items.is_empty()).then_some(right as f64 / items.len() as f64));
        let same = |item: &(&ExtractAnswer, Map<String, Value>), name: &String| {
            item.0.record[name] == item.1[name]
        };
        let mut out = Map::new();
        for name in self.fields.keys() {
            let right = items.iter().filter(|item| same(item, name)).count();
            out.insert(format!("exact_match.{name}"), share(right));
        }
        let whole = |item: &&(&ExtractAnswer, Map<String, Value>)| {
            self.fields.keys().all(|name| same(item, name))
        };
        out.insert(
            "full_record_match".into(),
            share(items.iter().filter(whole).count()),
        );
        let [mut both, mut either] = [0usize; 2];
        for (answer, gold) in items {
            for name in self.fields.keys() {
                let (p, g) = (answer.record[name].is_null(), gold[name].is_null());
                both += usize::from(p && g);
                either += usize::from(p) + usize::from(g);
            }
        }
        let f1 = (either > 0).then_some(2.0 * both as f64 / either as f64);
        out.insert("null_f1".into(), metric(f1));
        out
    }
}

impl Field {
    /// A label that is not null, in the form of an answer's value.
    fn gold(&self, label: &Value, text: &str) -> Result<Value, String> {
        match self {
            Self::Enum { options } => {
                let name = match label.as_str() {
                    Some(s) => s.trim().to_string(),
                    None => label.to_string(),
                };
                let known = options.iter().find(|o| o.eq_ignore_ascii_case(&name));
                known
                    .map(|o| json!(o))
                    .ok_or_else(|| format!("{label} is not one of the options {options:?}"))
            }
            Self::Bool {} => parse_noul_ground_truth(label)
                .map(Value::from)
                .ok_or_else(|| format!("{label} is not true, false, or null")),
            Self::Span { .. } => {
                let value = match label {
                    Value::Object(_) => {
                        let [start, end] = byte_span(label, text)?;
                        text[start..end].to_string()
                    }
                    other => written(other)?,
                };
                self.value_of(&value).ok_or_else(|| {
                    format!("{value:?} does not pass the field's own `pattern` or `value_type`")
                })
            }
        }
    }

    /// The value that `text` stands for, or `None` when `pattern` or `value_type` refuses it.
    fn value_of(&self, text: &str) -> Option<Value> {
        let Self::Span {
            pattern,
            value_type,
        } = self
        else {
            return None;
        };
        // ponytail: the pattern is compiled for each item, in microseconds next to a forward pass.
        let regex = pattern.as_deref().map(SysRegex::new).transpose().ok()?;
        if regex.is_some_and(|r| r.find_iter(text).next().is_none()) {
            return None;
        }
        match value_type {
            None => Some(json!(text)),
            Some(ValueType::Number) => parse_number(text).map(Value::from),
        }
    }

    /// The value of a `span` field: the most confident of the spans that pass its checks.
    fn span_answer(
        &self,
        (mut spans, absent): (Vec<Mark>, f64),
        text: &str,
    ) -> (Value, FieldAnswer) {
        let sure = |m: &Mark| m.confidence.unwrap_or(0.0);
        spans.sort_by(|a, b| sure(b).total_cmp(&sure(a)));
        for m in &spans {
            if let Some(value) = self.value_of(&text[m.start..m.end]) {
                let answer = FieldAnswer {
                    confidence: sure(m),
                    char_span: Some([m.start, m.end]),
                    rejected: None,
                };
                return (value, answer);
            }
        }
        let answer = FieldAnswer {
            confidence: spans.first().map_or(absent, |m| 1.0 - sure(m)),
            char_span: None,
            rejected: spans.first().map(|m| text[m.start..m.end].to_string()),
        };
        (Value::Null, answer)
    }
}

/// The text of a `span` field's label.
fn written(label: &Value) -> Result<String, String> {
    match label {
        Value::String(s) if !s.trim().is_empty() => Ok(s.trim().to_string()),
        Value::Number(n) => Ok(n.to_string()),
        _ => Err(format!(
            "{label} is not the field's text, {{\"start\", \"end\"}}, or null"
        )),
    }
}

/// Where a `span` field's label stands in `text`: its own offsets, else the first place that has
/// the label's text on its own.
fn place(label: &Value, text: &str) -> Result<[usize; 2], String> {
    if label.is_object() {
        return byte_span(label, text);
    }
    let value = written(label)?;
    let mut places = text.match_indices(&value).map(|(at, _)| at);
    let at = places.find(|&at| stands_alone(text, at, &value)).ok_or_else(|| {
        format!(
            "the text does not have {value:?} on its own. Write the value as the text has it, or give its place as {{\"start\": 14, \"end\": 42}} in UTF-8 bytes"
        )
    })?;
    Ok([at, at + value.len()])
}

/// Whether the `value` at `at` is no part of a longer word, number, or name, as 12 is in `12.50`,
/// `-12`, `24/12`, and `1'12`, and INV-7 in `INV-7-B`. An apostrophe and a no-break space part words,
/// as in `d'Acme`, and group digits.
fn stands_alone(text: &str, at: usize, value: &str) -> bool {
    let word = |c: Option<char>| c.is_some_and(|c| c.is_alphanumeric() || c == '_');
    let digit = |c: Option<char>| c.is_some_and(|c| c.is_ascii_digit());
    // `edge` is the value's own character, `near` the one beside it, and `far` the next one.
    let joined = |edge, near, far| match near {
        Some('.' | ',' | ':' | '/' | '\'' | '’' | '\u{A0}' | '\u{202F}') => {
            digit(edge) && digit(far)
        }
        Some('-') => word(edge) && word(far),
        near => (word(edge) || edge == Some('-')) && word(near),
    };
    let mut left = text[..at].chars().rev();
    let mut right = text[at + value.len()..].chars();
    let first = value.chars().next();
    let signed = digit(first) && text[..at].ends_with(['-', '−']);
    !signed
        && !joined(first, left.next(), left.next())
        && !joined(value.chars().next_back(), right.next(), right.next())
}

/// A decimal number. Commas can stand between groups of three digits, as in `1,250.00`.
fn parse_number(text: &str) -> Option<f64> {
    let digits = text.trim_start_matches(['+', '-']);
    let (whole, fraction) = digits.split_once('.').unwrap_or((digits, ""));
    let number = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    let mut groups = whole.split(',');
    let first = groups.next().unwrap_or_default();
    let grouped = whole.contains(',');
    let well_formed = !first.is_empty()
        && number(first)
        && number(fraction)
        && (!grouped || first.len() <= 3)
        && groups.all(|g| g.len() == 3 && number(g))
        && text.len() - digits.len() <= 1;
    let value = well_formed.then(|| text.replace(',', "").parse::<f64>().ok())??;
    value.is_finite().then_some(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEXT: &str = "Facture INV-207 für Müller: 1,250.50 EUR, déjà payée.";

    fn invoice() -> ExtractQuestion {
        serde_json::from_value(json!({"fields": {
            "currency": {"kind": "enum", "options": ["USD", "EUR", "GBP"]},
            "invoice_id": {"kind": "span", "pattern": "^INV-[0-9]+$"},
            "amount": {"kind": "span", "value_type": "number"},
            "is_duplicate": {"kind": "bool"},
        }}))
        .unwrap()
    }

    #[test]
    fn numbers_have_commas_only_between_thousands() {
        for (text, value) in [
            ("1250", 1250.0),
            ("1,250.50", 1250.5),
            ("-12,000,000", -12e6),
            ("0.5", 0.5),
        ] {
            assert_eq!(parse_number(text), Some(value), "{text}");
        }
        for text in [
            "", "1,25", "12,5000", "1.2.3", "INV-7", "1e9", "--1", ".5", "inf", ",",
        ] {
            assert_eq!(parse_number(text), None, "{text}");
        }
    }

    #[test]
    fn a_label_is_never_a_part_of_a_longer_number_or_name() {
        for (text, label, at) in [
            ("Total 12.50, tax 12", json!(12), 17),
            (
                "The rate is 1,250.50 and the total is 250 USD",
                json!(250),
                38,
            ),
            ("3.12 items. Total 12 EUR", json!(12), 18),
            ("Total -12 then 12.", json!(12), 15),
            ("On 24/12, at 12:30: 12, please", json!("12"), 20),
            ("INV-7-B is old. Now INV-7", json!("INV-7"), 20),
            ("10-12 of -12", json!(-12), 9),
            ("Id: INV-7- paid", json!("INV-7"), 4),
            ("Total 1\u{A0}250, tax 250", json!(250), 18),
            ("Total 1\u{202F}250, tax 250", json!(250), 19),
            ("Total 1'250, tax 250", json!(250), 17),
            ("La facture d'Acme", json!("Acme"), 13),
        ] {
            let place = place(&label, text);
            assert_eq!(place.map(|p| p[0]), Ok(at), "{label} in {text:?}");
        }
        let err = place(&json!(12), "Total 12.50").unwrap_err();
        assert!(err.contains("\"start\": 14"), "{err}");
    }

    #[test]
    fn a_label_becomes_the_labels_of_the_heads() {
        let q = invoice();
        let label = json!({"currency": "eur", "invoice_id": "INV-207", "amount": "1,250.50"});
        let labels: BTreeMap<String, Value> = q
            .head_labels("inv", &label, TEXT)
            .unwrap()
            .into_iter()
            .collect();
        let at = TEXT.find("1,250.50").unwrap();
        assert_eq!(
            json!(labels),
            json!({
                "inv.amount": [{"start": at, "end": at + 8, "label": "amount"}],
                "inv.currency": "EUR", "inv.currency.null": false,
                "inv.invoice_id": [{"start": 8, "end": 15, "label": "invoice_id"}],
                "inv.is_duplicate.null": true,
            })
        );
        let gold = q.gold(&label, TEXT).unwrap();
        assert_eq!(
            Value::Object(gold),
            json!({"amount": 1250.5, "currency": "EUR", "invoice_id": "INV-207", "is_duplicate": null})
        );
        for (label, why) in [
            (
                json!({"curency": "EUR"}),
                "'curency' is not one of the question's fields",
            ),
            (json!({"currency": "CHF"}), "is not one of the options"),
            (
                json!({"is_duplicate": "perhaps"}),
                "is not true, false, or null",
            ),
            (
                json!({"invoice_id": "207"}),
                "does not pass the field's own `pattern`",
            ),
            (
                json!({"invoice_id": "INV-20"}),
                "the text does not have \"INV-20\"",
            ),
            (
                json!({"amount": {"start": 22, "end": 23}}),
                "UTF-8 byte offsets",
            ),
        ] {
            let err = q.head_labels("inv", &label, TEXT).unwrap_err();
            assert!(err.contains(why), "{label}: {err}");
        }
    }

    #[test]
    fn a_record_has_null_for_an_absent_field_and_no_answer_from_nan() {
        let q = invoice();
        let part =
            json!({"type": "noul", "confidence": 1.0, "noul": 0.2, "probabilities": {"true": 0.2}});
        let part: DecisionAnswer = serde_json::from_value(part).unwrap();
        let plain = q.heads("inv").into_iter();
        let plain = plain.filter(|(_, head)| matches!(head, Entry::Plain(_)));
        let mut answers: BTreeMap<_, _> = plain.map(|(id, _)| (id, part.clone())).collect();
        let unread = Token {
            span: [0, 7],
            logits: Vec::new(),
        };
        let tokens = ["inv.amount", "inv.invoice_id"];
        let tokens = tokens.map(|id| (id.to_string(), vec![unread.clone()]));
        let tokens = tokens.into();
        let got = q.answer("inv", &answers, &tokens, TEXT).unwrap();
        assert_eq!(got.record["is_duplicate"], false);
        assert_eq!(got.unread_spans, [[0, 7]]);
        for field in ["currency", "is_duplicate"] {
            let absent = answers.get_mut(&absent_id("inv", field)).unwrap();
            absent.noul = Some(0.9);
        }
        let got = q.answer("inv", &answers, &tokens, TEXT).unwrap();
        assert!(got.record.values().all(Value::is_null), "{:?}", got.record);
        assert_eq!(got.fields["currency"].confidence, 0.9);
        let absent = answers.get_mut("inv.currency.null").unwrap();
        absent.noul = Some(f64::NAN);
        absent.probabilities.insert("true".into(), f64::NAN);
        let err = q.answer("inv", &answers, &tokens, TEXT).unwrap_err();
        assert!(err.contains("NaN for 'inv.currency.null'"), "{err}");
    }

    #[test]
    fn checks_run_after_the_prediction_and_null_is_an_answer() {
        let q = invoice();
        let mark = |part: &str, confidence: f64| {
            let start = TEXT.find(part).unwrap();
            Mark {
                turn_id: None,
                start,
                end: start + part.len(),
                label: "x".into(),
                confidence: Some(confidence),
            }
        };
        let id = &q.fields["invoice_id"];
        // The pattern refuses the more confident span, so the next one counts.
        let spans = vec![mark("INV-207", 0.6), mark("Müller", 0.9)];
        let (value, answer) = id.span_answer((spans, 0.2), TEXT);
        assert_eq!(value, "INV-207");
        assert_eq!(answer.char_span, Some([8, 15]));
        // Both of these pass, so the surer one counts, and not the first one.
        let spans = vec![mark("207", 0.6), mark("1,250.50", 0.9)];
        assert_eq!(q.fields["amount"].span_answer((spans, 0.2), TEXT).0, 1250.5);
        let (value, answer) = id.span_answer((vec![mark("Müller", 0.9)], 0.2), TEXT);
        assert!(value.is_null());
        assert_eq!(answer.rejected.as_deref(), Some("Müller"));
        assert!((answer.confidence - 0.1).abs() < 1e-9);
        let (value, answer) = id.span_answer((vec![], 0.8), TEXT);
        assert!(value.is_null() && answer.rejected.is_none());
        assert_eq!(answer.confidence, 0.8);

        let record = |id: Value, amount: Value| {
            let record = json!({"amount": amount, "currency": "EUR", "invoice_id": id, "is_duplicate": null});
            ExtractAnswer {
                record: record.as_object().unwrap().clone(),
                fields: BTreeMap::new(),
                confidence: 1.0,
                unread_spans: Vec::new(),
            }
        };
        let gold = record(json!("INV-207"), Value::Null).record;
        let (right, wrong) = (
            record(json!("INV-207"), Value::Null),
            record(json!("INV-207"), json!(5.0)),
        );
        let got = q.metrics(&[(&right, gold.clone()), (&wrong, gold)]);
        assert_eq!(got["exact_match.amount"], 0.5);
        assert_eq!(got["exact_match.currency"], 1.0);
        assert_eq!(got["full_record_match"], 0.5);
        // 3 absent fields were found, 4 are absent, and none was made up: 2 * 3 / (3 + 4).
        assert_eq!(got["null_f1"], 0.8571);
        assert!(q.metrics(&[]).values().all(Value::is_null));
    }
}
