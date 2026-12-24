use anyhow::Result;
use std::collections::BTreeMap;
use std::io::{self, BufRead};

use super::file::{FileSource, LabelNotes};
use super::traits::{DataItem, DataSource};
use crate::model::Question;

/// Ingests data streamed from standard input.
pub struct StdinSource;

impl StdinSource {
    pub fn new() -> Self {
        Self
    }
}

impl Default for StdinSource {
    fn default() -> Self {
        Self::new()
    }
}

/// One item per line: a JSON record, or else plain text.
fn read_lines(
    lines: impl BufRead,
    questions: Option<&BTreeMap<String, Question>>,
) -> Result<Vec<DataItem>> {
    let mut items = Vec::new();
    let mut notes = LabelNotes::default();
    for (idx, line) in lines.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let value = serde_json::from_str(trimmed)
            .unwrap_or_else(|_| serde_json::json!({ "text": trimmed }));
        let id = format!("stdin:{idx}");
        items.push(FileSource::json_value_to_item(
            id, value, "stdin", questions, &mut notes,
        ));
    }
    for warning in notes.warnings("stdin") {
        eprintln!("⚠️  {warning}");
    }
    Ok(items)
}

impl DataSource for StdinSource {
    fn name(&self) -> &str {
        "StdinSource"
    }

    fn read_items(&self) -> Result<Vec<DataItem>> {
        read_lines(io::stdin().lock(), None)
    }

    fn read_items_for(&self, questions: &BTreeMap<String, Question>) -> Result<Vec<DataItem>> {
        read_lines(io::stdin().lock(), Some(questions))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A line with a `source_uri` was taken as it is, so a `label` in it was lost.
    #[test]
    fn stdin_follows_the_label_rule_of_a_file() {
        let input = r#"{"id":"a","state":"hi","source_uri":"a.jsonl","label":true}

{"text":"hi","target_vip":true,"target_audience":"teens","gt_other":1}
plain text"#;
        let questions = BTreeMap::from([("vip".to_string(), Question::new_noul("VIP?"))]);
        let items = read_lines(input.as_bytes(), Some(&questions)).unwrap();
        let seen: Vec<_> = items
            .iter()
            .map(|i| (i.id.as_str(), i.state_text(), i.ground_truth.clone()))
            .collect();
        let gt = |v| Some(serde_json::from_value(v).unwrap());
        assert_eq!(
            seen,
            [
                ("a", "hi".into(), gt(serde_json::json!({"vip": true}))),
                (
                    "stdin:2",
                    r#"{"text":"hi","target_audience":"teens"}"#.into(),
                    gt(serde_json::json!({"vip": true, "other": 1}))
                ),
                ("stdin:3", "plain text".into(), None),
            ]
        );
    }
}
