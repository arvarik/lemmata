use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::BTreeMap;

use crate::engine::eval::QuestionJudge;
use crate::engine::probe::probe_labels;

/// The option of a choice by which a model abstains: it says that it cannot decide.
const ABSTAIN: &str = "abstain";

/// The text of [`ABSTAIN`] in a schema that does not have the option in its own words.
const ABSTAIN_DESCRIPTION: &str = "none of the other options fits, or the text does not say enough";

/// Primitive question types supported natively by Laya System 1 models.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum QuestionType {
    /// Pick one label from a set of discrete candidates.
    #[default]
    Choice,
    /// Return an ordinal rubric value (e.g. 0 to 4).
    Score,
    /// Return calibrated probability for a boolean assertion (True/False).
    Noul,
}

/// A typed question schema definition conforming to the Laya request specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(remote = "Self")] // the derived functions, which the impls below call
pub struct Question {
    #[serde(rename = "type")]
    pub qtype: QuestionType,
    pub instructions: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criteria: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hypothesis_template: Option<String>,
    /// Whether a model may abstain here. A choice then has the option `abstain`: reading the schema
    /// adds it when it is missing. A score or a yes/no question has no such option, so only a model
    /// with a signal of its own abstains there.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub allow_abstain: bool,
}

impl<'de> Deserialize<'de> for Question {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        let mut question = Self::deserialize(from)?;
        question.add_abstain_option();
        Ok(question)
    }
}

impl Serialize for Question {
    fn serialize<S: Serializer>(&self, to: S) -> Result<S::Ok, S::Error> {
        Self::serialize(self, to)
    }
}

impl Question {
    fn add_abstain_option(&mut self) {
        let is_abstain = |o: &String| o.split(':').next().is_some_and(is_abstain);
        if !self.allow_abstain
            || self.qtype != QuestionType::Choice
            || self.render_options().iter().any(is_abstain)
        {
            return;
        }
        match &mut self.criteria {
            Some(serde_json::Value::Object(options)) => {
                options.insert(ABSTAIN.into(), ABSTAIN_DESCRIPTION.into());
            }
            Some(serde_json::Value::Array(options)) => {
                options.push(format!("{ABSTAIN}: {ABSTAIN_DESCRIPTION}").into());
            }
            _ => {}
        }
    }

    /// Whether a model that picks `option` abstains.
    pub(crate) fn abstains_by(&self, option: &str) -> bool {
        self.allow_abstain && self.qtype == QuestionType::Choice && is_abstain(option)
    }

    /// Whether `answer` picked the option to abstain.
    pub(crate) fn picks_abstain(&self, answer: &DecisionAnswer) -> bool {
        match &answer.selected_labels {
            Some(set) => set.iter().any(|option| self.abstains_by(option)),
            None => (answer.choice.iter()).any(|option| self.abstains_by(option)),
        }
    }

    /// Notes in `answer` whether the model picked the option to abstain, and its probability. An
    /// abstention by a signal of the model's own stays.
    pub(crate) fn note_abstention(&self, answer: &mut DecisionAnswer) {
        let mut options = answer.probabilities.iter();
        if let Some((_, p)) = options.find(|(option, _)| self.abstains_by(option)) {
            answer.abstain_prob = Some(*p);
            answer.abstained = Some(answer.abstained == Some(true) || self.picks_abstain(answer));
        }
    }

    pub fn new_choice(instructions: impl Into<String>, labels: Vec<String>) -> Self {
        let mut map = serde_json::Map::new();
        for label in labels {
            map.insert(label, serde_json::Value::Null);
        }
        Self {
            qtype: QuestionType::Choice,
            instructions: instructions.into(),
            criteria: Some(serde_json::Value::Object(map)),
            hypothesis_template: None,
            allow_abstain: false,
        }
    }

    pub fn new_score(instructions: impl Into<String>, levels: Vec<String>) -> Self {
        let arr = levels.into_iter().map(serde_json::Value::String).collect();
        Self {
            qtype: QuestionType::Score,
            instructions: instructions.into(),
            criteria: Some(serde_json::Value::Array(arr)),
            hypothesis_template: None,
            allow_abstain: false,
        }
    }

    pub fn new_noul(instructions: impl Into<String>) -> Self {
        Self {
            qtype: QuestionType::Noul,
            instructions: instructions.into(),
            criteria: None,
            hypothesis_template: None,
            allow_abstain: false,
        }
    }

    pub fn with_hypothesis_template(mut self, tpl: impl Into<String>) -> Self {
        self.hypothesis_template = Some(tpl.into());
        self
    }

    /// Extract rendered option texts for this question.
    pub fn render_options(&self) -> Vec<String> {
        match self.qtype {
            QuestionType::Choice => {
                if let Some(serde_json::Value::Object(map)) = &self.criteria {
                    map.iter()
                        .map(|(k, v)| {
                            if let Some(desc) = v.as_str() {
                                format!("{k}: {desc}")
                            } else {
                                k.clone()
                            }
                        })
                        .collect()
                } else if let Some(serde_json::Value::Array(arr)) = &self.criteria {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(|s| s.to_string()))
                        .collect()
                } else {
                    vec![]
                }
            }
            QuestionType::Score => {
                if let Some(serde_json::Value::Array(arr)) = &self.criteria {
                    arr.iter()
                        .enumerate()
                        .map(|(i, v)| {
                            let text = v.as_str().unwrap_or("");
                            format!("level {i}: {text}")
                        })
                        .collect()
                } else {
                    vec!["level 0".into(), "level 1".into(), "level 2".into()]
                }
            }
            QuestionType::Noul => {
                let (f_desc, t_desc) = self.noul_descriptions().unwrap_or_default();
                let or =
                    |d: String, default: &str| if d.is_empty() { default.to_string() } else { d };
                vec![
                    format!("false: {}", or(f_desc, "no, the statement does not hold")),
                    format!("true: {}", or(t_desc, "yes, the statement holds")),
                ]
            }
        }
    }

    /// The `noul` false and true descriptions the schema gives, from either
    /// `{"false": "...", "true": "..."}` or `["false: ...", "true: ..."]`. `None` when it gives neither.
    pub fn noul_descriptions(&self) -> Option<(String, String)> {
        let (mut f, mut t) = (String::new(), String::new());
        match &self.criteria {
            Some(serde_json::Value::Object(map)) => {
                let get = |k: &str| map.get(k).and_then(|v| v.as_str()).unwrap_or("").trim();
                (f, t) = (get("false").to_string(), get("true").to_string());
            }
            Some(serde_json::Value::Array(arr)) => {
                for (key, desc) in arr.iter().filter_map(|v| v.as_str()?.split_once(':')) {
                    match key.trim().to_lowercase().as_str() {
                        "false" => f = desc.trim().to_string(),
                        "true" => t = desc.trim().to_string(),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        (!f.is_empty() || !t.is_empty()).then_some((f, t))
    }

    /// Validate that the question has sufficient options and fits within the Laya head token budget.
    pub fn validate(&self, qid: &str, head_budget: usize) -> Result<Vec<String>, String> {
        let mut warnings = Vec::new();
        let options = self.render_options();

        match self.qtype {
            QuestionType::Choice => {
                if options.len() < 2 {
                    return Err(format!(
                        "Choice question '{}' must specify at least 2 candidate options",
                        qid
                    ));
                }
            }
            QuestionType::Score => {
                if options.len() < 2 {
                    return Err(format!(
                        "Score question '{}' requires at least 2 rubric levels",
                        qid
                    ));
                }
            }
            QuestionType::Noul => {}
        }
        if self.allow_abstain && self.qtype != QuestionType::Choice {
            warnings.push(format!(
                "Question '{qid}' allows to abstain, but it is no choice: only a model with an abstain signal of its own can do that."
            ));
        }

        let est_tokens: usize = options.iter().map(|o| estimate_tokens(o)).sum::<usize>()
            + estimate_tokens(&self.instructions).saturating_sub(4);

        if est_tokens > head_budget {
            warnings.push(format!(
                "Question '{}' options (~{} tokens) exceed head budget ({} tokens). Truncation will degrade accuracy.",
                qid, est_tokens, head_budget
            ));
        }

        Ok(warnings)
    }
}

fn is_abstain(option: &str) -> bool {
    option.trim().eq_ignore_ascii_case(ABSTAIN)
}

/// Estimate subword token count for both whitespace-delimited and non-Latin/CJK scripts.
pub fn estimate_tokens(text: &str) -> usize {
    let word_tokens = text.split_whitespace().count() * 4 / 3;
    let non_latin = text
        .chars()
        .filter(|&c| c as u32 > 0x024F && !c.is_whitespace())
        .count();
    word_tokens + non_latin + 1
}

/// The answer returned by Laya for a single question.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DecisionAnswer {
    #[serde(rename = "type")]
    pub qtype: QuestionType,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub choice: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_labels: Option<Vec<String>>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub noul: Option<f64>,

    pub confidence: f64,

    pub probabilities: BTreeMap<String, f64>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub act_probability: Option<f64>,
    /// Raw (pre-temperature) option logits in option order. Energy-based OOD scoring needs them,
    /// because probabilities lose the logsumexp term.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logits: Option<Vec<f64>>,
    /// The windows that weighed most in the answer, at most 3 by weight, when the state was read
    /// in several windows (sliding windows over a long text).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<Vec<Evidence>>,
    /// Whether the model itself did not decide: it picked the option to abstain, or it is less sure
    /// than its own calibrated threshold (vega-U, a model on a server, or an ensemble with such an
    /// answer of a member). `None` where it cannot say so: the question has no such option, and the
    /// model gave no signal. This is not a deferral: `lemmata defer` compares the risk of the answers
    /// with a threshold, and never keeps an item with an abstention.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abstained: Option<bool>,
    /// The probability of the option to abstain, 0 to 1. `None` where the question has no such option.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abstain_prob: Option<f64>,
    /// Whether the input is unlike the data that the model was calibrated on. Only vega-U sets it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unbound: Option<bool>,
}

impl DecisionAnswer {
    /// Whether the answer needs a review: the model abstained, or its uncertainty reaches
    /// `threshold`.
    pub fn escalates(&self, threshold: f64) -> bool {
        self.abstained == Some(true) || self.act_probability.unwrap_or(0.0) >= threshold
    }
}

/// One window of a state read in several windows: where it is, how much the window pooling
/// weighed it, and how strongly its own logits back the answer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    /// The window's position among the state's windows, from 0.
    pub window_idx: usize,
    /// Ids of the item's evidence units (trajectory turns) that the window overlaps.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub turn_ids: Vec<String>,
    /// Byte offsets `[start, end)` of the window in the state text, as in `EvidenceUnit::char_span`.
    pub char_span: [usize; 2],
    /// The window's pooling weight. The weights of all the state's windows sum to 1.
    pub weight: f64,
    /// `z[winner] - max(z[j], j != winner)` over the window's logits `z`, where the winner is the
    /// top option of the pooled logits. Negative when the window favours another option.
    pub margin_delta: f64,
    /// Up to 160 characters of the window, from the start of the last error unit that starts in
    /// it, else of the first unit that starts in it, else from the window's start.
    pub excerpt: String,
}

/// The overall response for a single state input across all questions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionResult {
    pub model: String,
    pub answers: BTreeMap<String, DecisionAnswer>,
    pub input_tokens: usize,
    pub latency_ms: f64,
}

/// A node in a hierarchical decision tree: either a recursive subtree or a terminal leaf question.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum HierarchicalNode {
    Subtree(Box<HierarchicalSchema>),
    Leaf(Question),
}

impl HierarchicalNode {
    pub fn question(&self) -> &Question {
        match self {
            HierarchicalNode::Subtree(sub) => &sub.coarse,
            HierarchicalNode::Leaf(q) => q,
        }
    }

    pub fn is_leaf(&self) -> bool {
        match self {
            HierarchicalNode::Subtree(sub) => sub.branches.is_empty(),
            HierarchicalNode::Leaf(_) => true,
        }
    }
}

/// Validation report for a hierarchical schema against head token budgets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HierarchicalValidationReport {
    pub root_tokens: usize,
    pub max_branch_tokens: usize,
    pub total_leaf_classes: usize,
    pub branch_count: usize,
    pub warnings: Vec<String>,
    pub valid: bool,
}

/// A hierarchical decision schema structuring high-cardinality classification into coarse-to-fine stages.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HierarchicalSchema {
    /// The coarse / root question (supports "coarse" or "root" in JSON)
    #[serde(alias = "root")]
    pub coarse: Question,

    /// Sub-branches mapping candidate option keys to child questions or subtrees
    #[serde(default, alias = "subtrees")]
    pub branches: BTreeMap<String, HierarchicalNode>,
}

impl HierarchicalSchema {
    /// Load a hierarchical schema from a JSON file.
    pub fn load_from_file<P: AsRef<std::path::Path>>(path: P) -> anyhow::Result<Self> {
        let path = path.as_ref();
        let content = crate::engine::primitives::schema_text(path)?;
        Self::from_json_str(&content)
            .map_err(|e| crate::engine::primitives::unsupported(path).unwrap_or(e))
    }

    /// Parse a hierarchical schema from a JSON string (supports single schema or map wrapper).
    pub fn from_json_str(content: &str) -> anyhow::Result<Self> {
        // It has a `coarse` question too, and the others would go away without a message.
        if serde_json::from_str(content).is_ok_and(|q| crate::engine::hierarchical::is_taxonomy(&q))
        {
            anyhow::bail!(
                "These are the questions of a taxonomy as a flat map, as a training run saves them. Use the taxonomy file, which has them under `branches`"
            );
        }
        if let Ok(schema) = serde_json::from_str::<HierarchicalSchema>(content) {
            return Ok(schema);
        }
        if let Ok(map) = serde_json::from_str::<BTreeMap<String, HierarchicalSchema>>(content)
            && let Some((_name, schema)) = map.into_iter().next()
        {
            return Ok(schema);
        }
        anyhow::bail!(
            "Failed to parse JSON as HierarchicalSchema (requires 'coarse'/'root' question and optional 'branches'/'subtrees')"
        )
    }

    /// Calculate total leaf classes in this hierarchy
    pub fn total_leaf_count(&self) -> usize {
        let leaves = |label: &String| match self.branch(label) {
            Some(HierarchicalNode::Leaf(q)) => q.render_options().len(),
            Some(HierarchicalNode::Subtree(sub)) => sub.total_leaf_count(),
            None => 1,
        };
        probe_labels(&self.coarse).iter().map(leaves).sum()
    }

    fn judge(&self) -> QuestionJudge {
        QuestionJudge::new("", &self.coarse, &BTreeMap::new())
    }

    /// The branch below `label`, an option of the coarse question.
    pub(crate) fn branch(&self, label: &str) -> Option<&HierarchicalNode> {
        self.branches.get(label).or_else(|| {
            let judge = self.judge();
            let option = judge.find(label)?;
            let mut branches = self.branches.iter();
            let branch = branches.find(|(key, _)| judge.find_option(key) == Some(option));
            branch.map(|(_, node)| node)
        })
    }

    /// Calculate maximum tree depth (1 for single coarse, 2 for coarse + branch, etc.)
    pub fn max_depth(&self) -> usize {
        if self.branches.is_empty() {
            return 1;
        }
        let branch_depth = self
            .branches
            .values()
            .map(|node| match node {
                HierarchicalNode::Leaf(_) => 1,
                HierarchicalNode::Subtree(sub) => sub.max_depth(),
            })
            .max()
            .unwrap_or(0);
        1 + branch_depth
    }

    /// Validate the entire hierarchy against a model checkpoint head token budget.
    pub fn validate(&self, head_budget: usize) -> Result<HierarchicalValidationReport, String> {
        let mut warnings = Vec::new();

        // 1. Validate coarse question
        let coarse_warnings = self.coarse.validate("coarse_root", head_budget)?;
        warnings.extend(coarse_warnings);

        let coarse_options = self.coarse.render_options();
        let root_tokens: usize = coarse_options.iter().map(|o| estimate_tokens(o)).sum();

        let mut max_branch_tokens = 0;

        // 2. Validate all branch questions and ensure every branch key maps to a coarse option
        let judge = self.judge();
        for (branch_key, node) in &self.branches {
            if judge.find_option(branch_key).is_none() {
                return Err(format!(
                    "Hierarchical schema branch key '{}' does not match any coarse option",
                    branch_key
                ));
            }
            match node {
                HierarchicalNode::Leaf(q) => {
                    let branch_warnings =
                        q.validate(&format!("branch:{}", branch_key), head_budget)?;
                    warnings.extend(branch_warnings);
                    let b_tokens: usize =
                        q.render_options().iter().map(|o| estimate_tokens(o)).sum();
                    if b_tokens > max_branch_tokens {
                        max_branch_tokens = b_tokens;
                    }
                }
                HierarchicalNode::Subtree(sub) => {
                    let sub_report = sub.validate(head_budget)?;
                    warnings.extend(sub_report.warnings);
                    if sub_report.root_tokens > max_branch_tokens {
                        max_branch_tokens = sub_report.root_tokens;
                    }
                    if sub_report.max_branch_tokens > max_branch_tokens {
                        max_branch_tokens = sub_report.max_branch_tokens;
                    }
                }
            }
        }

        let total_leaves = self.total_leaf_count();
        let branch_count = self.branches.len();

        Ok(HierarchicalValidationReport {
            root_tokens,
            max_branch_tokens,
            total_leaf_classes: total_leaves,
            branch_count,
            warnings,
            valid: true,
        })
    }

    fn max_stage_tokens(&self) -> usize {
        let root_tokens: usize = self
            .coarse
            .render_options()
            .iter()
            .map(|o| estimate_tokens(o))
            .sum();
        let branch_max = self
            .branches
            .values()
            .map(|n| match n {
                HierarchicalNode::Leaf(q) => {
                    q.render_options().iter().map(|o| estimate_tokens(o)).sum()
                }
                HierarchicalNode::Subtree(sub) => sub.max_stage_tokens(),
            })
            .max()
            .unwrap_or(0);
        root_tokens.max(branch_max)
    }

    fn render_branches_into(&self, out: &mut String, base_indent: &str) {
        let coarse_options = self.coarse.render_options();
        let total_coarse = coarse_options.len();
        let labels = probe_labels(&self.coarse);
        for (i, (key, opt)) in labels.iter().zip(&coarse_options).enumerate() {
            let is_last_coarse = i + 1 == total_coarse;
            let prefix = if is_last_coarse {
                "└── "
            } else {
                "├── "
            };
            let child_indent = format!(
                "{}{}",
                base_indent,
                if is_last_coarse { "    " } else { "│   " }
            );

            if let Some(node) = self.branch(key) {
                match node {
                    HierarchicalNode::Leaf(q) => {
                        let sub_opts = q.render_options();
                        let sub_tokens: usize = sub_opts.iter().map(|o| estimate_tokens(o)).sum();
                        out.push_str(&format!(
                            "{}{}{}: {} ({} sub-options, ~{} tokens)\n",
                            base_indent,
                            prefix,
                            key,
                            q.instructions,
                            sub_opts.len(),
                            sub_tokens
                        ));
                        let sub_total = sub_opts.len();
                        for (si, sopt) in sub_opts.iter().enumerate() {
                            let is_last_sub = si + 1 == sub_total;
                            let sub_prefix = if is_last_sub {
                                "└── "
                            } else {
                                "├── "
                            };
                            out.push_str(&format!("{}{}{}\n", child_indent, sub_prefix, sopt));
                        }
                    }
                    HierarchicalNode::Subtree(sub) => {
                        let sub_opts = sub.coarse.render_options();
                        let sub_tokens: usize = sub_opts.iter().map(|o| estimate_tokens(o)).sum();
                        out.push_str(&format!(
                            "{}{}{}: [Subtree: {} ({} options, ~{} tokens)]\n",
                            base_indent,
                            prefix,
                            key,
                            sub.coarse.instructions,
                            sub_opts.len(),
                            sub_tokens
                        ));
                        sub.render_branches_into(out, &child_indent);
                    }
                }
            } else {
                out.push_str(&format!(
                    "{}{}{}: (Leaf at root level)\n",
                    base_indent, prefix, opt
                ));
            }
        }
    }

    /// Render visual ASCII tree diagram of the hierarchy
    pub fn render_ascii_tree(&self, head_budget: usize) -> String {
        let mut out = String::new();
        let coarse_options = self.coarse.render_options();
        let root_tokens: usize = coarse_options.iter().map(|o| estimate_tokens(o)).sum();

        out.push_str(&format!(
            "Root: {} ({} options, ~{} tokens / budget {})\n",
            self.coarse.instructions,
            coarse_options.len(),
            root_tokens,
            head_budget
        ));

        self.render_branches_into(&mut out, "");

        let leaves = self.total_leaf_count();
        let max_stage = self.max_stage_tokens();
        out.push_str("\nSummary:\n");
        out.push_str(&format!("- Total Leaf Classes: {}\n", leaves));
        out.push_str(&format!("- Coarse Branches: {}\n", self.branches.len()));
        out.push_str(&format!(
            "- Max Tokens per Stage: {} / {}\n",
            max_stage, head_budget
        ));
        out.push_str(&format!("- Tree Depth: {} levels\n", self.max_depth()));

        out
    }
}

/// Whether the quoted mail starts at this line. `next` are the lines after it.
fn is_quote_header(line: &str, next: &[&str]) -> bool {
    let t = line.trim();
    let lower = t.to_lowercase();
    // `From: Berlin` can be part of the message. A mail's own header has more fields below it.
    let has_mail_fields = || {
        next.iter().take(6).any(|l| {
            let l = l.trim_start().to_lowercase();
            l.starts_with("sent:")
                || l.starts_with("subject:")
                || (l.starts_with("date:") && lower.contains('@'))
        })
    };
    (lower.starts_with("on ") && lower.ends_with("wrote:") && t.len() <= 310)
        || (t.starts_with("--")
            && (lower.contains("original message") || lower.contains("forwarded message")))
        || (t.len() >= 8 && t.chars().all(|c| c == '_'))
        || (lower.starts_with("from: ") && has_mail_fields())
}

/// Whether `lines[i]` starts the signature.
fn is_signature_start(lines: &[&str], i: usize) -> bool {
    let line = lines[i].trim();
    if line.len() > 40 {
        return false;
    }
    let lower = line.to_lowercase();
    if ["iphone", "ipad", "android", "mobile"]
        .iter()
        .any(|device| lower.starts_with(&format!("sent from my {device}")))
    {
        return true;
    }
    // A short mail can open with "Thanks". Its signature has a message before it, and a name after.
    let words_before = lines[..i].iter().flat_map(|l| l.split_whitespace());
    let next = lines[i + 1..].iter().find(|l| !l.trim().is_empty());
    let closing = || is_closing_phrase(line) && !next.is_some_and(|l| reads_like_a_sentence(l));
    // `--` is the mark that mail programs put above a signature, whatever it says.
    words_before.count() >= 3 && (line == "--" || closing())
}

/// "Best regards", "Thanks for your help!", or "Cheers, Ana", but not "Best option is a refund".
fn is_closing_phrase(line: &str) -> bool {
    const PHRASES: &str =
        "best|kind regards|warm regards|many thanks|thank you|thanks|regards|cheers|sincerely";
    const MORE: &str = "a|advance|again|all|and|assistance|attention|best|for|help|in|kind|lot|much|regards|so|support|the|time|very|wishes|your";
    let rest = PHRASES.split('|').find_map(|phrase| {
        let (head, rest) = line.split_at_checked(phrase.len())?;
        let ends = !rest.starts_with(char::is_alphanumeric);
        (head.eq_ignore_ascii_case(phrase) && ends).then_some(rest)
    });
    rest.is_some_and(|rest| {
        let names: Vec<&str> = rest
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty() && !MORE.split('|').any(|m| m.eq_ignore_ascii_case(w)))
            .collect();
        names.len() <= 3 && names.iter().all(|w| w.starts_with(char::is_uppercase))
    })
}

/// Most of its words are in lower case, unlike a name, a job title, or an address.
fn reads_like_a_sentence(line: &str) -> bool {
    let words: Vec<&str> = line
        .split_whitespace()
        .filter(|w| w.starts_with(char::is_alphabetic))
        .collect();
    let lower = words.iter().filter(|w| w.starts_with(char::is_lowercase));
    words.len() >= 3 && lower.count() * 2 > words.len()
}

/// A legal notice about the mail itself. One word such as "confidential" does not make one: a
/// paragraph that is taken for a notice is deleted.
fn is_disclaimer(paragraph: &str) -> bool {
    const ABOUT_THE_MAIL: &str = "this email|this e-mail|this message|this communication|\
        this transmission|person or entity to wh|if you are not the intended recipient";
    const LEGAL_TERMS: &str = "confidential|privileged|intended solely|intended only|solely for|\
        intended recipient|intended for the recipient|addressee|if you have received|in error|\
        notify the sender|prohibited|unauthorized|unauthorised|disseminat|disclosure";
    // Mail programs also write "e-mail" with the hyphen that does not break a line, and NFKC makes
    // the other one of it.
    let lower = paragraph.to_lowercase();
    let lower = lower.replace(['\u{2010}', '\u{2011}'], "-");
    let text = lower.split_whitespace().collect::<Vec<_>>().join(" ");
    let found = |terms: &str| terms.split('|').filter(|t| text.contains(t)).count();
    found(ABOUT_THE_MAIL) >= 1 && found(LEGAL_TERMS) >= 2
}

/// Clean raw email body by stripping quoted reply headers, `>` quote lines, signatures, and legal disclaimers.
pub fn clean_email_body(body: &str, max_chars: usize) -> String {
    let norm = body.replace("\r\n", "\n").replace('\r', "\n");
    let raw: Vec<&str> = norm.split('\n').collect();
    let mut lines = Vec::new();
    for (i, line) in raw.iter().enumerate() {
        if is_quote_header(line, &raw[i + 1..]) && !lines.is_empty() {
            break;
        }
        if line.trim_start().starts_with('>') {
            continue;
        }
        lines.push(line.trim_end());
    }
    let start_idx = ((lines.len() * 3 / 5).min(lines.len().saturating_sub(8))).max(1);
    let cut = (start_idx..lines.len())
        .find(|&i| is_signature_start(&lines, i))
        .unwrap_or(lines.len());
    let mut paragraphs = Vec::new();
    let mut cur_para = Vec::new();
    for line in &lines[..cut] {
        if line.trim().is_empty() {
            if !cur_para.is_empty() {
                paragraphs.push(cur_para.join("\n"));
                cur_para.clear();
            }
        } else {
            let collapsed = line
                .split([' ', '\t'])
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            cur_para.push(collapsed);
        }
    }
    if !cur_para.is_empty() {
        paragraphs.push(cur_para.join("\n"));
    }
    // A mail that is one legal paragraph is what its sender wrote, not a notice below it.
    if !paragraphs.iter().all(|p| is_disclaimer(p)) {
        paragraphs.retain(|p| !is_disclaimer(p));
    }
    let joined = paragraphs.join("\n\n");
    joined
        .char_indices()
        .nth(max_chars)
        .map(|(i, _)| joined[..i].to_string())
        .unwrap_or(joined)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noul_descriptions_read_object_and_array_forms() {
        let q = |criteria| Question {
            qtype: QuestionType::Noul,
            instructions: "Escalate?".into(),
            criteria,
            hypothesis_template: None,
            allow_abstain: false,
        };
        let object = q(Some(
            serde_json::json!({"false": "routine", "true": "urgent"}),
        ));
        let array = q(Some(serde_json::json!(["false: routine", "true: urgent"])));
        for question in [object, array] {
            assert_eq!(
                question.noul_descriptions(),
                Some(("routine".into(), "urgent".into()))
            );
            assert_eq!(
                question.render_options(),
                ["false: routine", "true: urgent"]
            );
        }
        let bare = q(None);
        assert_eq!(bare.noul_descriptions(), None);
        assert_eq!(bare.render_options()[1], "true: yes, the statement holds");
    }
}
