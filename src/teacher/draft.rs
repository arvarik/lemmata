//! `lemmata schema infer --llm`: a language model writes the text of the inferred questions, through
//! teacher.py. Their types and their options stay those of the labelled data.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::process::Stdio;

use anyhow::{Result, bail};
use serde_json::{Map, Value, json};

use super::label::{Teacher, answer_id, check_usd, cost_of, read_answer, url_and_model};
use crate::engine::InferredSchemaResult;
use crate::model::{Question, QuestionType, estimate_tokens};

/// Characters of each example text that the model reads.
const EXAMPLE_CHARS: usize = 300;

/// Replace the instructions and the criteria in `inferred` with what `teacher` writes, for at most
/// `max_usd` US dollars. A question that gets no text keeps its own, and a note says so. Returns what
/// it cost.
pub fn write_questions(
    teacher: &Teacher,
    inferred: &mut InferredSchemaResult,
    max_usd: Option<f64>,
) -> Result<f64> {
    teacher.check("--llm")?;
    check_usd("--max-llm-usd", max_usd)?;
    if let Teacher::Provider { spec, .. } = teacher
        && let Some((provider, ..)) = url_and_model(spec)
    {
        bail!(
            "--llm {provider}: gives one letter per question, and no text. Use openai:<model>, and set OPENAI_BASE_URL for a server of your own"
        );
    }
    let mut lines = String::new();
    for (qid, q) in &inferred.schema {
        // The question and the names of its options need tokens too.
        let budget = inferred.token_budgets[qid].1.saturating_sub(24) * 3 / 4;
        let words = (budget / q.render_options().len().max(1)).saturating_sub(4);
        let examples: BTreeMap<&String, Vec<String>> = (inferred.examples[qid].iter())
            .map(|(option, texts)| {
                let cut = |text: &String| text.chars().take(EXAMPLE_CHARS).collect();
                (option, texts.iter().map(cut).collect())
            })
            .collect();
        let line =
            json!({"id": qid, "draft": q, "examples": examples, "max_words": words.clamp(3, 15)});
        lines += &format!("{line}\n");
    }
    let mut cmd = teacher.command(max_usd)?;
    let mut child = teacher.spawn(cmd.stdin(Stdio::piped()).stdout(Stdio::piped()))?;
    let mut stdin = child.stdin.take().expect("stdin is piped");
    let writer = std::thread::spawn(move || stdin.write_all(lines.as_bytes()));
    let out = child.wait_with_output()?;
    let _ = writer.join();

    let (mut cost, mut written) = (0.0, BTreeSet::new());
    for line in String::from_utf8_lossy(&out.stdout).lines() {
        let answer = read_answer(line);
        cost += cost_of(&answer).unwrap_or(0.0);
        let Some(qid) = answer_id(&answer) else {
            continue;
        };
        let (Some(q), Some(draft)) = (inferred.schema.get_mut(&qid), answer.get("draft")) else {
            continue;
        };
        let Some(new) = with_text(q, draft) else {
            continue;
        };
        let budget = inferred.token_budgets[&qid].1;
        match new.validate(&qid, budget) {
            Ok(warnings) => inferred.notes.extend(warnings),
            Err(_) => continue,
        }
        let options = new.render_options();
        let tokens = options.iter().map(|o| estimate_tokens(o) + 1).sum();
        inferred.token_budgets.insert(qid.clone(), (tokens, budget));
        *q = new;
        written.insert(qid);
    }
    // teacher.py told why on stderr.
    if written.is_empty() {
        bail!("--llm wrote no question (${cost:.4} spent), so nothing is saved");
    }
    for qid in inferred.schema.keys().filter(|q| !written.contains(*q)) {
        inferred.notes.push(format!(
            "--llm wrote nothing for '{qid}', which keeps the text from its keywords"
        ));
    }
    Ok(cost)
}

/// `q` with the text of `draft`, or `None` when an option gets none.
fn with_text(q: &Question, draft: &Value) -> Option<Question> {
    let text = |option: &str| {
        draft["options"]
            .get(option)
            .filter(|t| t.is_string())
            .cloned()
    };
    let mut q = q.clone();
    q.instructions = draft["instructions"].as_str()?.to_string();
    q.criteria = Some(match (q.criteria, q.qtype) {
        (Some(Value::Object(options)), QuestionType::Choice) => (options.keys())
            .map(|key| Some((key.clone(), text(key)?)))
            .collect::<Option<Map<_, _>>>()?
            .into(),
        (Some(Value::Array(levels)), QuestionType::Score) => (0..levels.len())
            .map(|level| text(&level.to_string()))
            .collect::<Option<Vec<_>>>()?
            .into(),
        _ => json!({"false": text("false")?, "true": text("true")?}),
    });
    Some(q)
}
