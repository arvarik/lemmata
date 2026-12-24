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
