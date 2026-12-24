use anyhow::{Result, bail};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::traits::{DataItem, DataSource};
use crate::engine::dataset::{ImportConfig, Loader};
use crate::engine::hierarchical::{is_taxonomy, level_name};
use crate::engine::metrics::resolve_ground_truth_for_question;
use crate::model::Question;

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
            let known = named_question(&id, questions).is_some();
            return if by_colon || known || prefix == "gt" {
                Column::LabelOf(id)
            } else {
                Column::MaybeLabelOf(id)
            };
        }
    }
    Column::Input
}

/// The question that a column called `id` answers, in the spelling of the schema. In a taxonomy it
/// is a level (`coarse`, `fine`), because a column `cards` can be an input: `node_columns` tells.
pub(crate) fn find_question<'a>(id: &str, questions: Option<&'a Questions>) -> Option<&'a str> {
    let known = named_question(id, questions)?;
    (!is_taxonomy(questions?) || level_name(known).is_some()).then_some(known)
}

/// The question, or the level of a taxonomy, that a label names: `gt_id`, or `id` in `ground_truth`.
pub(crate) fn named_question<'a>(id: &str, questions: Option<&'a Questions>) -> Option<&'a str> {
    let questions = questions?;
    let known = questions
        .get_key_value(id)
        .or_else(|| questions.iter().find(|(k, _)| k.eq_ignore_ascii_case(id)));
    match known {
        Some((known, _)) => Some(known),
        None => level_name(id).filter(|_| is_taxonomy(questions)),
    }
}

/// [`named_question`], or `id` itself when the schema does not have it.
fn question_id(id: &str, questions: Option<&Questions>) -> String {
    named_question(id, questions).unwrap_or(id).to_string()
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
        if questions.is_some_and(|q| !q.is_empty()) && named_question(&id, questions).is_none() {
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
        .and_then(|q| q.keys().next())
        .map(String::as_str);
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
            (question, Some(value)) => {
                // A question can be called `label` itself. Its answers are for no other question.
                let own = || find_question(column, questions).or(only_question);
                match question.map(String::as_str).or_else(own) {
                    Some(id) => named.push((id.to_string(), column, column, value)),
                    None => unnamed.push((column, value)),
                }
            }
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
        let Some(converted) = convert("default", column, value.clone())? else {
            continue;
        };
        // A class number that stands for "pos" does not repeat the same number in another column.
        let copied = same_answer(&converted, value)
            && named.iter().any(|(_, _, _, v)| same_answer(v, value));
        if copied || gt.values().any(|known| same_answer(known, &converted)) {
            continue;
        }
        let alone = BTreeMap::from([("default".to_string(), converted.clone())]);
        let answers = |(id, q): (&String, &Question)| {
            let total = questions.map_or(0, BTreeMap::len);
            !gt.contains_key(id)
                && resolve_ground_truth_for_question(Some(&alone), id, q, total).is_some()
        };
        // A path of a taxonomy is an option of no question. `label_nodes` checks it.
        let adds = !gt.contains_key("default")
            && (questions.is_some_and(is_taxonomy) || questions.into_iter().flatten().any(answers));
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
    /// Columns called like a question that hold its labels.
    pub(crate) answers: BTreeSet<String>,
    /// Columns called like a question that stay in the model's input, beside a `--label-map`.
    pub(crate) named: BTreeSet<String>,
    /// The columns called like a node of a taxonomy, from `node_columns`.
    pub(crate) nodes: BTreeMap<String, (String, Option<bool>)>,
    /// Those of them that stay in the model's input, because they have no label of the node.
    pub(crate) others: BTreeSet<String>,
    /// Label columns of a question that the schema does not have.
    unused: BTreeSet<String>,
    /// Columns that nothing reads, because a flag names the ones of the input.
    pub(crate) left_out: BTreeSet<String>,
    /// How many items have labels that disagree, and what is wrong with the first of them.
    conflicts: usize,
    first_conflict: String,
    /// What is wrong with a label's value, and in how many items.
    bad_labels: BTreeMap<String, usize>,
    /// Rows with a label whose byte offsets do not fit the cleaned text.
    pub(crate) wrong_offsets: Vec<String>,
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
        if !self.answers.is_empty() {
            out.push(format!(
                "{source}: {:?} have the name of a question, so they are read as its labels, and the model does not see them. If one is an input, give it another name",
                self.answers
            ));
        }
        if !self.named.is_empty() {
            out.push(format!(
                "{source}: {:?} have the name of a question, and the model reads them as input. If they hold the answers, make them labels with `dataset import --label-map <question>=<column>`",
                self.named
            ));
        }
        if !self.others.is_empty() {
            out.push(format!(
                "{source}: {:?} have the name of a question, but none of its options, so the model reads them as input. If they hold the answers, correct the values",
                self.others
            ));
        }
        if !self.unused.is_empty() {
            out.push(format!(
                "{source}: {:?} are labels of no question in the schema. The model does not read them, and they stay in `ground_truth`",
                self.unused
            ));
        }
        if !self.left_out.is_empty() {
            out.push(format!(
                "{source}: {:?} are left out, because `--text-col` or `--state-cols` names the input. To keep them beside the text, use `--meta-cols`",
                self.left_out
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

/// `"Sales"` and `"sales"`, or `1` and `"1"`, are the same answer.
fn same_answer(a: &serde_json::Value, b: &serde_json::Value) -> bool {
    let text = |v: &serde_json::Value| match v.as_str() {
        Some(s) => s.trim().to_lowercase(),
        None => v.to_string(),
    };
    text(a) == text(b)
}

/// Ingests data from a single local file.
pub struct FileSource {
    path: PathBuf,
}

impl FileSource {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Reads `path` without a schema. A `label_x`, `target_x`, or `x` column then stays an input:
    /// only [`DataSource::read_items_for`] knows which `x` is a question.
    pub fn parse_file(path: &Path) -> Result<Vec<DataItem>> {
        Self::parse_file_for(path, None)
    }

    fn parse_file_for(path: &Path, questions: Option<&Questions>) -> Result<Vec<DataItem>> {
        let config = ImportConfig::reading(questions);
        let mut loader = Loader::new(&config, false);
        let items = read_whole_file(&mut loader, path)?;
        loader.report.warn();
        Ok(items)
    }
}

/// The items of `path`, for a command that has no report to show which rows it left out. A damaged
/// line of a `.jsonl` file is skipped with a warning, and `finetune` counts the lines again. In the
/// other formats nobody would notice that rows are missing, so it is an error.
pub(super) fn read_whole_file(loader: &mut Loader, path: &Path) -> Result<Vec<DataItem>> {
    let skipped = loader.report.skipped_malformed;
    let warnings = loader.report.warnings.len();
    let items = loader.read_file(path)?;
    let jsonl = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));
    if loader.report.skipped_malformed > skipped && !jsonl {
        let why = loader.report.warnings.split_off(warnings).join("\n");
        bail!("{why}\nCorrect the rows, or leave them out with `dataset import`");
    }
    Ok(items)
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
    use crate::engine::dataset::{RawFile, json_record};

    fn read(id: &str, val: serde_json::Value, questions: Option<&Questions>) -> DataItem {
        let config = ImportConfig::reading(questions);
        let mut rows = RawFile::default();
        rows.rows.push((1, json_record(val)));
        let mut loader = Loader::new(&config, false);
        loader.add(rows, id, "test", "test").unwrap().remove(0)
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
