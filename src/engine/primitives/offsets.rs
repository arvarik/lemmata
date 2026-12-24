//! The byte offsets of labels and turns, for a command that cleans the text they count in.

use std::borrow::Cow;
use std::collections::BTreeMap;

use anyhow::{Result, anyhow, bail};
use serde_json::Value;

use crate::datasource::trajectory::{is_trajectory, item_transform};
use crate::datasource::{DataItem, EvidenceUnit};

/// Whether a label or a turn of a row has byte offsets into its text.
pub(crate) fn counts_bytes(
    labels: Option<&BTreeMap<String, Value>>,
    turns: &[EvidenceUnit],
) -> bool {
    !turns.is_empty() || labels.into_iter().flatten().any(|(_, l)| has_offsets(l))
}

/// As the labels of `span` and `extract` questions can.
fn has_offsets(label: &Value) -> bool {
    match label {
        Value::Object(map) if map.contains_key("start") && map.contains_key("end") => true,
        Value::Object(map) => map.values().any(has_offsets),
        Value::Array(list) => list.iter().any(has_offsets),
        _ => false,
    }
}

/// The text of a state before and after `clean` changed the strings in it. The text of a state with
/// several fields is JSON.
pub(crate) struct Cleaned<'a> {
    old: Cow<'a, str>,
    new: Cow<'a, str>,
    clean: &'a dyn Fn(&str) -> String,
    /// The offsets of labels count in what `--trajectory-format` or `--preprocessor` makes of the
    /// state, and not in this text.
    rewritten: bool,
}

impl<'a> Cleaned<'a> {
    pub(crate) fn new(old: &'a Value, new: &'a Value, clean: &'a dyn Fn(&str) -> String) -> Self {
        Self {
            old: DataItem::state_to_text(old),
            new: DataItem::state_to_text(new),
            clean,
            rewritten: item_transform().is_active() || is_trajectory(old),
        }
    }

    /// Move the offsets of `labels` and `turns` to the new text. Turns that are no longer there are
    /// left out. For such a label, the error names its question.
    pub(crate) fn move_offsets(
        &self,
        labels: Option<&mut BTreeMap<String, Value>>,
        turns: &mut Vec<EvidenceUnit>,
    ) -> Result<()> {
        let spans: Option<Vec<_>> = turns.iter().map(|t| self.moved(t.char_span)).collect();
        match spans {
            Some(spans) => {
                for (turn, span) in turns.iter_mut().zip(spans) {
                    turn.char_span = span;
                }
            }
            None => turns.clear(),
        }
        let mut labels = labels.into_iter().flatten();
        labels.try_for_each(|(id, label)| self.move_label(id, label))
    }

    fn move_label(&self, id: &str, label: &mut Value) -> Result<()> {
        let wrong = || {
            anyhow!(
                "The label {label} of question '{id}' does not fit the text after it was cleaned. Correct `start` and `end`, or clean the text before you label it"
            )
        };
        let at = |key: &str| label.get(key)?.as_u64().map(|n| n as usize);
        if let (Some(start), Some(end)) = (at("start"), at("end")) {
            if self.rewritten {
                bail!(
                    "The label {label} of question '{id}' counts in the text that --trajectory-format or --preprocessor makes, so it cannot move with the text that is cleaned here. Clean the text before you label it"
                );
            }
            let moved = self.moved([start, end]).filter(|[start, end]| start < end);
            let [start, end] = moved.ok_or_else(wrong)?;
            (label["start"], label["end"]) = (start.into(), end.into());
            return Ok(());
        }
        match label {
            Value::Object(map) => map.values_mut().try_for_each(|v| self.move_label(id, v)),
            Value::Array(list) => list.iter_mut().try_for_each(|v| self.move_label(id, v)),
            _ => Ok(()),
        }
    }

    /// Where `[start, end)` of the old text is in the new one. `None` when the new text does not
    /// have the cleaned text of this part, after what the cleaning left of the text before it.
    fn moved(&self, [start, end]: [usize; 2]) -> Option<[usize; 2]> {
        let (_, in_string) = self.cleaned(self.old.get(..start)?, false)?;
        let (part, _) = self.cleaned(self.old.get(start..end)?, in_string)?;
        let (until, _) = self.cleaned(self.old.get(..end)?, false)?;
        let found = self.new.starts_with(&until) && until.ends_with(&part);
        found.then(|| [until.len() - part.len(), until.len()])
    }

    /// What the cleaning makes of `part` of the old text, and whether that ends in a string of the
    /// JSON. `in_string` says whether it starts in one.
    fn cleaned(&self, part: &str, mut in_string: bool) -> Option<(String, bool)> {
        if let Cow::Borrowed(_) = self.old {
            return Some(((self.clean)(part), false)); // the state is one string, and no JSON
        }
        let (mut out, mut rest) = (String::new(), part);
        loop {
            if !in_string {
                let Some(quote) = rest.find('"') else {
                    out.push_str(rest);
                    return Some((out, false));
                };
                out.push_str(&rest[..=quote]);
                rest = &rest[quote + 1..];
            }
            // The string ends at the first quote that is not escaped.
            let mut escaped = false;
            let end = rest.find(|c| {
                let ends = c == '"' && !escaped;
                escaped = c == '\\' && !escaped;
                ends
            });
            let written = &rest[..end.unwrap_or(rest.len())];
            rest = end.map_or("", |end| &rest[end + 1..]);
            if rest.starts_with(':') {
                out.push_str(written); // the name of a field, which no command cleans
            } else {
                let text: String = serde_json::from_str(&format!("\"{written}\"")).ok()?;
                let text = serde_json::to_string(&(self.clean)(&text)).ok()?;
                out.push_str(&text[1..text.len() - 1]);
            }
            if end.is_none() {
                return Some((out, true));
            }
            out.push('"');
            in_string = false;
        }
    }
}
