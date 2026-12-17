//! The teacher loop's first two steps. `select` picks the pool rows System 1 is least sure of,
//! and `label` sends them to a teacher LLM (`--teacher-cmd`, or the embedded `teacher.py` runner)
//! and keeps the answers that pass the audit gate. lemmata itself makes no network calls: the
//! teacher is a child process.

pub mod label;
pub mod select;

use anyhow::{Result, bail};
use std::path::Path;

use crate::datasource::DataItem;

/// Whether `item` carries a teacher label (`metadata.label_source = "teacher:..."`).
pub fn is_teacher_row(item: &DataItem) -> bool {
    item.metadata
        .get("label_source")
        .and_then(|v| v.as_str())
        .is_some_and(|s| s.starts_with("teacher:"))
}

/// Val, cal, and test hold gold labels only: refuse a teacher row in `file`.
fn ensure_gold_only(items: &[DataItem], file: &Path) -> Result<()> {
    if let Some(item) = items.iter().find(|i| is_teacher_row(i)) {
        bail!(
            "{} holds the teacher-labelled row {:?}. Val, cal, and test must hold gold labels only: teacher rows belong in train",
            file.display(),
            item.id
        );
    }
    Ok(())
}
