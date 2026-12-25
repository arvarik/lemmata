use anyhow::Result;
use std::collections::BTreeMap;
use std::io::{self, BufRead};

use super::traits::{DataItem, DataSource};
use crate::engine::dataset::{ImportConfig, Loader, RawFile, json_record};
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
    let mut file = RawFile::default();
    let mut broken = Vec::new();
    for (idx, line) in lines.lines().enumerate() {
        let line = line?;
        let trimmed = line.trim_start_matches('\u{FEFF}').trim();
        if trimmed.is_empty() {
            continue;
        }
        let value = serde_json::from_str(trimmed).unwrap_or_default();
        let record = json_record(value).or_else(|_| {
            if trimmed.starts_with('{') {
                broken.push(idx + 1);
            }
            json_record(trimmed.into())
        });
        file.rows.push((idx + 1, record));
    }
    if let Some(first) = broken.first() {
        crate::ui::warn(&format!(
            "stdin: {} line(s) start with `{{` and are not JSON, so all of the line is the text. The first is line {first}",
            broken.len()
        ));
    }
    let config = ImportConfig::reading(questions);
    let mut loader = Loader::new(&config, false);
    let items = loader.add(file, "stdin", "stdin", "stdin")?;
    loader.report.warn();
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
        // Some shells put a byte order mark before the first line.
        let input = "\u{FEFF}".to_string()
            + r#"{"id":"a","state":"hi","source_uri":"a.jsonl","label":true}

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
