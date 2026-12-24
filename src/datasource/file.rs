use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use super::traits::{DataItem, DataSource};
use crate::engine::metrics::resolve_ground_truth_for_question;
use crate::model::{Question, QuestionType};

type Questions = BTreeMap<String, Question>;
type Row = serde_json::Map<String, serde_json::Value>;

/// Fields that hold labels in every row, the most trusted first. None is ever an input.
const LABEL_FIELDS: [&str; 3] = ["ground_truth", "target", "label"];

/// What the name of a column says about it.
pub(crate) enum Column {
    Input,
    /// One of [`LABEL_FIELDS`].
    LabelField,
    /// The label of this question: `gt_x`, `gt:x`, `label:x`, `target:x`, or `target_x` when `x` is
    /// a question of the schema.
    LabelOf(String),
    /// `target_x` where `x` is no known question. It may be an input, such as `target_audience`.
    MaybeLabelOf(String),
}

/// The one rule that tells labels from inputs, for every reader. A label taken for an input is shown
/// to the model, and an input taken for a label is lost. Both give wrong results without an error.
pub(crate) fn classify_column(name: &str, questions: Option<&Questions>) -> Column {
    if LABEL_FIELDS.iter().any(|f| name.eq_ignore_ascii_case(f)) {
        return Column::LabelField;
    }
    for prefix in ["gt", "label", "target"] {
        let Some((head, rest)) = name.split_at_checked(prefix.len()) else {
            continue;
        };
        if !head.eq_ignore_ascii_case(prefix) || rest.len() < 2 {
            continue;
        }
        let by_colon = rest.starts_with(':');
        if let Some(id) = rest.strip_prefix([':', '_']) {
            let id = question_id(id, questions);
            // `gt` is lemmata's own prefix and no input has it. `target` and `label` are words.
            let known = questions.is_some_and(|q| q.contains_key(&id));
            return if by_colon || known || prefix == "gt" {
                Column::LabelOf(id)
            } else {
                Column::MaybeLabelOf(id)
            };
        }
    }
    Column::Input
}

/// The question called `id`, in the spelling of the schema.
pub(crate) fn find_question<'a>(id: &str, questions: Option<&'a Questions>) -> Option<&'a str> {
    let questions = questions?;
    let (known, _) = questions
        .get_key_value(id)
        .or_else(|| questions.iter().find(|(k, _)| k.eq_ignore_ascii_case(id)))?;
    Some(known)
}

/// [`find_question`], or `id` itself when the schema does not have it.
fn question_id(id: &str, questions: Option<&Questions>) -> String {
    find_question(id, questions).unwrap_or(id).to_string()
}

/// The label columns of `row`, the most trusted first, each with the question it names. `taken` are
/// columns that already have a use. `beside_state`: the input is in another field, so that no
/// `target_x` can be one.
pub(crate) fn label_columns(
    row: &Row,
    questions: Option<&Questions>,
    beside_state: bool,
    taken: impl Fn(&str) -> bool,
    notes: &mut LabelNotes,
) -> Vec<(String, Option<String>)> {
    let names: Vec<&String> = row.keys().filter(|name| !taken(name)).collect();
    let mut columns = Vec::new();
    for field in LABEL_FIELDS {
        let same = names.iter().filter(|name| name.eq_ignore_ascii_case(field));
        columns.extend(same.map(|name| (name.to_string(), None)));
    }
    for name in names {
        let id = match classify_column(name, questions) {
            Column::LabelOf(id) => id,
            Column::MaybeLabelOf(id) if beside_state => id,
            Column::MaybeLabelOf(_) => {
                notes.inputs.insert(name.clone());
                continue;
            }
            Column::LabelField | Column::Input => continue,
        };
        if questions.is_some_and(|q| !q.is_empty() && !q.contains_key(&id)) {
            notes.unused.insert(name.clone());
        }
        columns.push((name.clone(), Some(id)));
    }
    columns
}

/// Puts the labels in `columns` of `row` into `gt`, where the first one for a question counts.
/// `convert` gets a question, the name the label came under, and the label. Returns what the other
/// labels say against the first ones.
pub(crate) fn merge_labels(
    gt: &mut BTreeMap<String, serde_json::Value>,
    row: &Row,
    columns: &[(String, Option<String>)],
    questions: Option<&Questions>,
    convert: &mut impl FnMut(&str, &str, serde_json::Value) -> Result<Option<serde_json::Value>>,
) -> Result<Vec<String>> {
    let only_question = questions
        .filter(|q| q.len() == 1)
        .and_then(|q| q.keys().next());
    let mut named = Vec::new();
    let mut unnamed = Vec::new();
    for (column, question) in columns {
        match (question.as_ref(), row.get(column)) {
            (_, None) => {}
            (None, Some(serde_json::Value::Object(answers))) => {
                for (id, value) in answers {
                    named.push((question_id(id, questions), column, id, value));
                }
            }
            (question, Some(value)) => match question.or(only_question) {
                Some(id) => named.push((id.clone(), column, column, value)),
                None => unnamed.push((column, value)),
            },
        }
    }

    let mut against = Vec::new();
    for (id, column, name, value) in &named {
        let converted = convert(id, name, (*value).clone());
        let Some(first) = gt.get(id) else {
            if let Some(value) = converted? {
                gt.insert(id.clone(), value);
            }
            continue;
        };
        if !converted.is_ok_and(|v| v.is_none_or(|v| same_answer(&v, first))) {
            against.push(format!("`{column}` says {value} for '{id}', not {first}"));
        }
    }
    // `default` answers every question without an answer of its own. A label that only repeats a
    // named one must not be there, or it answers another question that has the same option.
    for (column, value) in unnamed {
        let repeats = |known: &serde_json::Value| same_answer(known, value);
        if named.iter().any(|(_, _, _, v)| repeats(v)) || gt.values().any(repeats) {
            continue;
        }
        let Some(converted) = convert("default", column, value.clone())? else {
            continue;
        };
        let alone = BTreeMap::from([("default".to_string(), converted.clone())]);
        let adds = !gt.contains_key("default")
            && questions.into_iter().flatten().any(|(id, q)| {
                let total = questions.map_or(0, BTreeMap::len);
                !gt.contains_key(id)
                    && resolve_ground_truth_for_question(Some(&alone), id, q, total).is_some()
            });
        if !gt.is_empty() && !adds {
            against.push(format!("`{column}` says {value}, unlike the other labels"));
        }
        gt.entry("default".to_string()).or_insert(converted);
    }
    Ok(against)
}

/// What a reader is not sure about, told once per file and not once per row.
#[derive(Default)]
pub(crate) struct LabelNotes {
    /// Columns that look like labels and stay in the model's input.
    inputs: BTreeSet<String>,
    /// Columns called like a question that stay in the model's input.
    pub(crate) named: BTreeSet<String>,
    /// Label columns of a question that the schema does not have.
    unused: BTreeSet<String>,
    /// How many items have labels that disagree, and what is wrong with the first of them.
    conflicts: usize,
    first_conflict: String,
    /// What is wrong with a label's value, and in how many items.
    bad_labels: BTreeMap<String, usize>,
}

impl LabelNotes {
    /// Records what [`merge_labels`] returned for the item `id`.
    pub(crate) fn add_conflict(&mut self, id: &str, against: &[String]) {
        if against.is_empty() {
            return;
        }
        if self.conflicts == 0 {
            self.first_conflict = format!("'{id}': {}", against.join(", "));
        }
        self.conflicts += 1;
    }

    pub(crate) fn add_bad_label(&mut self, problem: String) {
        *self.bad_labels.entry(problem).or_default() += 1;
    }

    pub(crate) fn warnings(&self, source: &str) -> Vec<String> {
        let mut out: Vec<String> = self
            .bad_labels
            .iter()
            .take(20)
            .map(|(problem, items)| format!("{source}: {problem}, in {items} item(s)"))
            .collect();
        if self.bad_labels.len() > out.len() {
            let more = self.bad_labels.len() - out.len();
            out.push(format!(
                "{source}: {more} more label values have such a problem"
            ));
        }
        if !self.inputs.is_empty() {
            out.push(format!(
                "{source}: {:?} may be labels, but no known question has that name, so the model reads them as input. If one is a label, use `dataset import --label-map <question>=<column>`",
                self.inputs
            ));
        }
        if !self.named.is_empty() {
            out.push(format!(
                "{source}: {:?} have the name of a question, and the model reads them as input. If they hold the answers, make them labels with `dataset import --label-map <question>=<column>`",
                self.named
            ));
        }
        if !self.unused.is_empty() {
            out.push(format!(
                "{source}: {:?} are labels of no question in the schema. The model does not read them, and they stay in `ground_truth`",
                self.unused
            ));
        }
        if self.conflicts > 0 {
            out.push(format!(
                "{source}: {} item(s) with labels that disagree, first {}. Correct them, or choose the column with `dataset import --label-map <question>=<column>`",
                self.conflicts, self.first_conflict
            ));
        }
        out
    }
}

/// Option names are text, and JSON may hold the label of one as a number: `{"tier": 0}`.
fn option_text(label: serde_json::Value) -> serde_json::Value {
    match label {
        serde_json::Value::Number(_) | serde_json::Value::Bool(_) => label.to_string().into(),
        serde_json::Value::Array(labels) => labels.into_iter().map(option_text).collect(),
        other => other,
    }
}

fn is_blank(v: &serde_json::Value) -> bool {
    v.is_null() || v.as_str().is_some_and(|s| s.trim().is_empty())
}

/// `"Sales"` and `"sales"`, or `1` and `"1"`, are the same answer.
fn same_answer(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    let text = |v: &serde_json::Value| match v.as_str() {
        Some(s) => s.trim().to_lowercase(),
        None => v.to_string(),
    };
    text(a) == text(b)
}

/// Takes the labels out of a row and leaves its inputs in their order.
fn take_labels(
    row: &mut Row,
    id: &str,
    questions: Option<&Questions>,
    beside_state: bool,
    notes: &mut LabelNotes,
) -> BTreeMap<String, serde_json::Value> {
    let columns = label_columns(row, questions, beside_state, |_| false, notes);
    let mut gt = BTreeMap::new();
    let mut keep = |qid: &str, _: &str, v| {
        let choice = questions
            .and_then(|q| q.get(qid))
            .is_some_and(|q| q.qtype == QuestionType::Choice);
        let v = if choice { option_text(v) } else { v };
        Ok((!is_blank(&v)).then_some(v))
    };
    // `keep` never fails, so neither does this.
    let against = merge_labels(&mut gt, row, &columns, questions, &mut keep).unwrap_or_default();
    notes.add_conflict(id, &against);
    for (column, _) in columns {
        row.shift_remove(&column);
    }
    if !beside_state {
        let called_like_a_question = |name: &&String| find_question(name, questions).is_some();
        notes
            .named
            .extend(row.keys().filter(called_like_a_question).cloned());
    }
    gt
}

/// Ingests data from a single local file.
pub struct FileSource {
    path: PathBuf,
}

impl FileSource {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Reads `path` without a schema. A `label_x` or `target_x` column then stays an input, and a
    /// warning says so: only [`DataSource::read_items_for`] knows which `x` is a question.
    pub fn parse_file(path: &Path) -> Result<Vec<DataItem>> {
        Self::parse_file_for(path, None)
    }

    pub(super) fn parse_file_for(
        path: &Path,
        questions: Option<&Questions>,
    ) -> Result<Vec<DataItem>> {
        if !path.exists() {
            bail!("Input file does not exist: {}", path.display());
        }

        if let Ok(meta) = std::fs::metadata(path)
            && meta.len() == 0
        {
            return Ok(vec![]);
        }

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_lowercase();

        let path_str = path.display().to_string();
        let mut notes = LabelNotes::default();

        let items = match ext.as_str() {
            "json" => Self::parse_json(path, questions, &mut notes),
            "jsonl" => Self::parse_jsonl(path, questions, &mut notes),
            "csv" => Self::parse_csv(path, questions, &mut notes),
            "txt" | "md" | "text" => Self::parse_plain_text(path),
            _ => {
                // Try JSON first, fallback to lines
                if let Ok(items) = Self::parse_json(path, questions, &mut notes) {
                    Ok(items)
                } else {
                    Self::parse_plain_text(path)
                }
            }
        }
        .with_context(|| format!("Failed to parse data file: {path_str}"))?;
        for warning in notes.warnings(&path_str) {
            eprintln!("⚠️  {warning}");
        }
        Ok(items)
    }

    fn parse_json(
        path: &Path,
        questions: Option<&Questions>,
        notes: &mut LabelNotes,
    ) -> Result<Vec<DataItem>> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let val: serde_json::Value = serde_json::from_reader(reader)?;
        let path_str = path.display().to_string();

        match val {
            serde_json::Value::Array(arr) => {
                let mut items = Vec::with_capacity(arr.len());
                for (i, v) in arr.into_iter().enumerate() {
                    items.push(Self::json_value_to_item(
                        format!(
                            "{}:{}",
                            path.file_stem().and_then(|s| s.to_str()).unwrap_or("item"),
                            i
                        ),
                        v,
                        &path_str,
                        questions,
                        notes,
                    ));
                }
                Ok(items)
            }
            serde_json::Value::Object(_) => {
                let id = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("item")
                    .to_string();
                Ok(vec![Self::json_value_to_item(
                    id, val, &path_str, questions, notes,
                )])
            }
            _ => bail!("JSON must be an object or array of objects"),
        }
    }

    fn parse_jsonl(
        path: &Path,
        questions: Option<&Questions>,
        notes: &mut LabelNotes,
    ) -> Result<Vec<DataItem>> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let path_str = path.display().to_string();
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("item");
        let mut items = Vec::new();

        for (idx, line) in reader.lines().enumerate() {
            let line = line?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<serde_json::Value>(trimmed) {
                Ok(val) => {
                    items.push(Self::json_value_to_item(
                        format!("{stem}:{idx}"),
                        val,
                        &path_str,
                        questions,
                        notes,
                    ));
                }
                Err(err) => {
                    eprintln!(
                        "⚠️  [line {}] Skipping malformed JSONL in {}: {}",
                        idx + 1,
                        path_str,
                        err
                    );
                }
            }
        }
        Ok(items)
    }

    fn parse_csv(
        path: &Path,
        questions: Option<&Questions>,
        notes: &mut LabelNotes,
    ) -> Result<Vec<DataItem>> {
        let file = File::open(path)?;
        let mut rdr = csv::Reader::from_reader(file);
        let raw_headers = rdr.headers()?.clone();
        let headers: Vec<String> = raw_headers
            .iter()
            .enumerate()
            .map(|(idx, h)| {
                if idx == 0 {
                    h.trim_start_matches('\u{feff}').trim().to_string()
                } else {
                    h.trim().to_string()
                }
            })
            .collect();
        let path_str = path.display().to_string();
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("item");

        let mut items = Vec::new();
        for (idx, result) in rdr.records().enumerate() {
            let record = result?;
            let mut map = serde_json::Map::new();
            let mut id = format!("{stem}:{idx}");

            for (header, val) in headers.iter().zip(record.iter()) {
                if header.eq_ignore_ascii_case("id") || header.eq_ignore_ascii_case("item_id") {
                    id = val.to_string();
                } else {
                    map.insert(header.clone(), serde_json::Value::String(val.to_string()));
                }
            }
            // Every other column of a CSV row is an input, a `state` column too.
            let gt = take_labels(&mut map, &id, questions, false, notes);

            let mut item = DataItem::new(id, serde_json::Value::Object(map), &path_str);
            if !gt.is_empty() {
                item = item.with_ground_truth(gt);
            }
            items.push(item);
        }
        Ok(items)
    }

    fn parse_plain_text(path: &Path) -> Result<Vec<DataItem>> {
        let content = std::fs::read_to_string(path)?;
        let path_str = path.display().to_string();
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("doc")
            .to_string();

        let state = serde_json::json!({
            "text": content,
            "filename": path.file_name().and_then(|s| s.to_str()).unwrap_or("unknown")
        });

        Ok(vec![DataItem::new(id, state, path_str)])
    }

    pub(super) fn json_value_to_item(
        default_id: String,
        val: serde_json::Value,
        source_uri: &str,
        questions: Option<&Questions>,
        notes: &mut LabelNotes,
    ) -> DataItem {
        match val {
            // `shift_remove` keeps the order of the other fields, which is the order the model reads.
            serde_json::Value::Object(mut map) => {
                let as_id = |v| match v {
                    serde_json::Value::String(s) => Some(s),
                    serde_json::Value::Number(n) => Some(n.to_string()),
                    _ => None,
                };
                let id = map
                    .shift_remove("id")
                    .and_then(as_id)
                    .or_else(|| map.shift_remove("item_id").and_then(as_id))
                    .unwrap_or(default_id);
                let has_state = map.contains_key("state");
                let gt = take_labels(&mut map, &id, questions, has_state, notes);

                // A "metadata" object is never model-visible, with or without an explicit "state".
                let metadata: BTreeMap<_, _> = match map.get("metadata") {
                    Some(serde_json::Value::Object(_)) => map
                        .shift_remove("metadata")
                        .and_then(|v| serde_json::from_value(v).ok())
                        .unwrap_or_default(),
                    _ => BTreeMap::new(),
                };
                let resolved_source = map
                    .shift_remove("source_uri")
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_else(|| source_uri.to_string());
                // If "state" is explicitly provided, treat this object as a canonical DataItem envelope
                // and preserve any sibling "evidence_units" field cleanly.
                let mut evidence_units = Vec::new();
                let state = if let Some(st) = map.shift_remove("state") {
                    evidence_units = map
                        .shift_remove("evidence_units")
                        .and_then(|v| serde_json::from_value(v).ok())
                        .unwrap_or_default();
                    st
                } else {
                    serde_json::Value::Object(map)
                };

                let mut item = DataItem::new(id, state, resolved_source);
                if !gt.is_empty() {
                    item = item.with_ground_truth(gt);
                }
                if !metadata.is_empty() {
                    item = item.with_metadata(metadata);
                }
                item.evidence_units = evidence_units;
                item
            }
            serde_json::Value::String(text) => {
                DataItem::new(default_id, serde_json::json!({ "text": text }), source_uri)
            }
            other => DataItem::new(default_id, other, source_uri),
        }
    }
}

impl DataSource for FileSource {
    fn name(&self) -> &str {
        "FileSource"
    }

    fn read_items(&self) -> Result<Vec<DataItem>> {
        Self::parse_file(&self.path)
    }

    fn read_items_for(&self, questions: &Questions) -> Result<Vec<DataItem>> {
        Self::parse_file_for(&self.path, Some(questions))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(id: &str, val: serde_json::Value, questions: Option<&Questions>) -> DataItem {
        let notes = &mut LabelNotes::default();
        FileSource::json_value_to_item(id.into(), val, "test", questions, notes)
    }

    #[test]
    fn test_json_value_to_item_with_label_variants() {
        // String label
        let val_str = serde_json::json!({
            "id": "item1",
            "text": "sample query",
            "label": "billing"
        });
        let item_str = read("default", val_str, None);
        assert_eq!(item_str.id, "item1");
        assert_eq!(
            item_str
                .ground_truth
                .unwrap()
                .get("default")
                .unwrap()
                .as_str()
                .unwrap(),
            "billing"
        );

        // Numeric label
        let val_num = serde_json::json!({
            "id": "item2",
            "text": "score query",
            "label": 3
        });
        let item_num = read("default", val_num, None);
        assert_eq!(
            item_num
                .ground_truth
                .unwrap()
                .get("default")
                .unwrap()
                .as_u64()
                .unwrap(),
            3
        );

        // Boolean label
        let val_bool = serde_json::json!({
            "id": "item3",
            "text": "bool query",
            "label": true
        });
        let item_bool = read("default", val_bool, None);
        assert!(
            item_bool
                .ground_truth
                .unwrap()
                .get("default")
                .unwrap()
                .as_bool()
                .unwrap()
        );

        // Multi-task prefixed labels (including mixed-case keys, numeric IDs, array labels, and DataItem metadata)
        let val_multi = serde_json::json!({
            "id": "item4",
            "text": "multi query",
            "gt_dept": "support",
            "label_urgency": 4,
            "GT_ticketType": "incident"
        });
        // Only the schema tells that `label_urgency` is a label. `gt_` columns always are.
        let without_schema = read("default", val_multi.clone(), None);
        assert_eq!(without_schema.ground_truth.as_ref().unwrap().len(), 2);
        assert_eq!(
            without_schema.state_text(),
            r#"{"text":"multi query","label_urgency":4}"#
        );
        let questions =
            ["dept", "urgency", "ticketType"].map(|id| (id.into(), Question::new_noul("?")));
        let item_multi = read("default", val_multi, Some(&questions.into()));
        let gt = item_multi.ground_truth.as_ref().unwrap();
        assert_eq!(gt.get("dept").unwrap().as_str().unwrap(), "support");
        assert_eq!(gt.get("urgency").unwrap().as_u64().unwrap(), 4);
        assert_eq!(gt.get("ticketType").unwrap().as_str().unwrap(), "incident");
        assert_eq!(item_multi.state_text(), "multi query");

        // Numeric ID + multi-label array ground truth
        let val_arr = serde_json::json!({
            "id": 42,
            "text": "refund and urgent outage",
            "label": ["billing", "urgent"]
        });
        let item_arr = read("default", val_arr, None);
        assert_eq!(item_arr.id, "42");
        assert_eq!(
            item_arr.ground_truth.unwrap()["default"],
            serde_json::json!(["billing", "urgent"])
        );

        // Canonical DataItem envelope round-trip preserves metadata without leaking into state
        let mut meta = BTreeMap::new();
        meta.insert("tenant".to_string(), serde_json::json!("acme"));
        let mut orig = DataItem::new("id_meta", serde_json::json!("clean text"), "src.jsonl")
            .with_metadata(meta);
        orig.evidence_units = vec![crate::datasource::EvidenceUnit {
            id: "T01".into(),
            label: Some("user".into()),
            error: false,
            char_span: [0, 5],
        }];
        let serialized = serde_json::to_value(&orig).unwrap();
        let restored = read("fallback", serialized, None);
        assert_eq!(restored.id, "id_meta");
        assert_eq!(restored.state_text(), "clean text");
        assert_eq!(restored.metadata["tenant"], serde_json::json!("acme"));
        assert_eq!(restored.evidence_units, orig.evidence_units);
        assert!(!restored.metadata.contains_key("evidence_units"));
    }
}
