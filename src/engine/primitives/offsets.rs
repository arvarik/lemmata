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

/// Checks every `{start, end}` span offset in `labels` against `state`'s UTF-8 byte bounds.
/// Returns one diagnostic per invalid offset (empty if all offsets fit or `state` is rewritten by
/// `--trajectory-format` / `--preprocessor`).
pub(crate) fn validate_span_offsets(
    state: &Value,
    labels: &BTreeMap<String, Value>,
) -> Vec<String> {
    if item_transform().is_active() || is_trajectory(state) {
        return Vec::new();
    }
    if !labels.values().any(has_offsets) {
        return Vec::new();
    }
    let text = DataItem::state_to_text(state);
    let mut problems = Vec::new();
    for (id, label) in labels {
        check_label_offsets(id, label, &text, &mut problems);
    }
    problems
}

fn check_label_offsets(id: &str, label: &Value, text: &str, problems: &mut Vec<String>) {
    match label {
        Value::Object(map)
            if map.contains_key("start")
                && map.contains_key("end")
                && (map["start"].is_number() || map["end"].is_number()) =>
        {
            let start_v = &map["start"];
            let end_v = &map["end"];
            let is_neg = |v: &Value| {
                v.as_i64().is_some_and(|n| n < 0) || v.as_f64().is_some_and(|n| n < 0.0)
            };
            if is_neg(start_v) || is_neg(end_v) {
                problems.push(format!(
                    "Question '{id}': span label {label} has a negative byte offset (state has {} bytes)",
                    text.len()
                ));
                return;
            }
            let (Some(start), Some(end)) = (
                start_v.as_u64().and_then(|n| usize::try_from(n).ok()),
                end_v.as_u64().and_then(|n| usize::try_from(n).ok()),
            ) else {
                problems.push(format!(
                    "Question '{id}': span label {label} must have non-negative integer `start` and `end` offsets"
                ));
                return;
            };
            let valid = start < end
                && end <= text.len()
                && text.get(start..end).is_some_and(|s| !s.trim().is_empty());
            if !valid {
                problems.push(format!(
                    "Question '{id}': span label {label} is out of bounds or invalid for state text ({} UTF-8 bytes)",
                    text.len()
                ));
            }
        }
        Value::Object(map) => {
            for v in map.values() {
                check_label_offsets(id, v, text, problems);
            }
        }
        Value::Array(list) => {
            for v in list {
                check_label_offsets(id, v, text, problems);
            }
        }
        _ => {}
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
        if !turns.is_empty() {
            match self.move_turn_spans(turns) {
                Some(spans) => {
                    for (turn, span) in turns.iter_mut().zip(spans) {
                        turn.char_span = span;
                    }
                }
                None => turns.clear(),
            }
        }
        let mut labels = labels.into_iter().flatten();
        labels.try_for_each(|(id, label)| self.move_label(id, label))
    }

    /// Moves all turn spans in O(L + T log T) via single-pass segment cleaning whenever segment
    /// cleaning composes cleanly to `self.new`, falling back to exact per-span [`Self::moved`]
    /// otherwise.
    fn move_turn_spans(&self, turns: &[EvidenceUnit]) -> Option<Vec<[usize; 2]>> {
        let len = self.old.len();
        for t in turns {
            let [s, e] = t.char_span;
            if s > e || e > len || !self.old.is_char_boundary(s) || !self.old.is_char_boundary(e) {
                return None;
            }
        }

        if let Some(fast) = self.move_turn_spans_fast(turns) {
            return Some(fast);
        }

        // Exact fallback: check the last turn first so truncated tails (e.g. email signature
        // stripping) bail in O(L) instead of scanning every preceding turn.
        if let Some(last) = turns.last() {
            self.moved(last.char_span)?;
        }
        turns.iter().map(|t| self.moved(t.char_span)).collect()
    }

    fn move_turn_spans_fast(&self, turns: &[EvidenceUnit]) -> Option<Vec<[usize; 2]>> {
        let len = self.old.len();
        let mut pts = Vec::with_capacity(turns.len() * 2 + 2);
        pts.push(0);
        pts.push(len);
        for t in turns {
            pts.push(t.char_span[0]);
            pts.push(t.char_span[1]);
        }
        pts.sort_unstable();
        pts.dedup();

        let mut combined = String::with_capacity(self.new.len());
        let mut new_pos = Vec::with_capacity(pts.len());
        let mut in_str = Vec::with_capacity(pts.len());
        let mut in_string = false;
        new_pos.push(0);
        in_str.push(false);
        for win in pts.windows(2) {
            let (seg_start, seg_end) = (win[0], win[1]);
            let (piece, next_in_string) = self.cleaned_at(seg_start, seg_end, in_string)?;
            combined.push_str(&piece);
            in_string = next_in_string;
            new_pos.push(combined.len());
            in_str.push(in_string);
        }
        if combined != self.new.as_ref() {
            return None;
        }

        let mut out = Vec::with_capacity(turns.len());
        for t in turns {
            let [s, e] = t.char_span;
            let i = pts.binary_search(&s).ok()?;
            let j = pts.binary_search(&e).ok()?;
            if j > i + 1 {
                // Overlapping turns: verify cleaning the whole span matches the concatenated piece.
                let (part, _) = self.cleaned_at(s, e, in_str[i])?;
                if part != combined[new_pos[i]..new_pos[j]] {
                    return None;
                }
            }
            out.push([new_pos[i], new_pos[j]]);
        }
        Some(out)
    }

    fn move_label(&self, id: &str, label: &mut Value) -> Result<()> {
        let wrong = |label: &Value| {
            anyhow!(
                "The label {label} of question '{id}' does not fit the text after it was cleaned. Correct `start` and `end`, or clean the text before you label it"
            )
        };
        if let Some(map) = label.as_object()
            && map.contains_key("start")
            && map.contains_key("end")
            && (map["start"].is_number() || map["end"].is_number())
        {
            let at = |key: &str| map.get(key)?.as_u64().and_then(|n| usize::try_from(n).ok());
            let (Some(start), Some(end)) = (at("start"), at("end")) else {
                return Err(wrong(label));
            };
            if self.rewritten {
                bail!(
                    "The label {label} of question '{id}' counts in the text that --trajectory-format or --preprocessor makes, so it cannot move with the text that is cleaned here. Clean the text before you label it"
                );
            }
            let moved = self.moved([start, end]).filter(|[start, end]| start < end);
            let [start, end] = moved.ok_or_else(|| wrong(label))?;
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

    /// Like [`Self::cleaned`], for `&self.old[from..to]`, looking past `to` when checking whether a
    /// closed JSON string is a field name followed by `:`.
    fn cleaned_at(&self, from: usize, to: usize, mut in_string: bool) -> Option<(String, bool)> {
        let part = self.old.get(from..to)?;
        if let Cow::Borrowed(_) = self.old {
            return Some(((self.clean)(part), false));
        }
        let mut out = String::with_capacity(part.len());
        let mut pos = from;
        while pos < to {
            if !in_string {
                let Some(rel_quote) = self.old[pos..to].find('"') else {
                    out.push_str(&self.old[pos..to]);
                    return Some((out, false));
                };
                out.push_str(&self.old[pos..pos + rel_quote + 1]);
                pos += rel_quote + 1;
            }
            let slice = &self.old[pos..to];
            let mut escaped = false;
            let end = slice.find(|c| {
                let ends = c == '"' && !escaped;
                escaped = c == '\\' && !escaped;
                ends
            });
            let written = &slice[..end.unwrap_or(slice.len())];
            let after_quote = end.map(|e| pos + e + 1);
            let is_field_name = after_quote.is_some_and(|at| self.old[at..].starts_with(':'));
            if is_field_name {
                out.push_str(written);
            } else {
                let text: String = serde_json::from_str(&format!("\"{written}\"")).ok()?;
                let text = serde_json::to_string(&(self.clean)(&text)).ok()?;
                out.push_str(&text[1..text.len() - 1]);
            }
            match after_quote {
                None => return Some((out, true)),
                Some(next) => {
                    out.push('"');
                    pos = next;
                    in_string = false;
                }
            }
        }
        Some((out, in_string))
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
