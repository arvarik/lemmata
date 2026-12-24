//! The health of agent trajectories. The doctor only reports it: nobody can make up what a run
//! lost.

use std::collections::HashSet;

use anyhow::Result;
use rayon::prelude::*;
use serde::Serialize;
use serde::de::IgnoredAny;

use super::{DoctorFinding, Row, Warn, finding, first_five, percentile, tokenizer};
use crate::datasource::trajectory::{Part, Turn, read_trajectory};
use crate::model::{ModelSpec, estimate_tokens};

/// The rows that hold an agent trajectory, as `--trajectory-format` reads it.
#[derive(Debug, Clone, Serialize)]
pub struct TrajectoryAudit {
    pub rows: usize,
    pub turns: usize,
    /// Turns per row.
    pub turns_p50: usize,
    pub turns_p95: usize,
    pub turns_max: usize,
    /// The share of the tokens that is tool output, before `--max-tool-chars` cuts it. Without
    /// the tokenizer of a model, the tokens are estimates.
    pub tool_output_share: f64,
    /// The share of the turns with an error.
    pub error_rate: f64,
    pub empty_turns: usize,
    pub cut_turns: usize,
    pub results_without_call: usize,
    pub calls_without_result: usize,
}

/// Per flaw: its code, what is counted, and what to do. [`Run::flaws`] has the same order.
const FLAWS: [(&str, &str, &str); 4] = [
    (
        "EMPTY_TURN",
        "Turns without text, a tool call, or a tool result",
        "look for text that the export lost",
    ),
    (
        "CUT_TURN",
        "Turns that are cut: the model stopped at its token limit, the arguments of a call have no end, or a note such as `[truncated]` says so",
        "export the whole turns, if their source has them",
    ),
    (
        "TOOL_RESULT_WITHOUT_CALL",
        "Tool results whose call (`tool_call_id`) no earlier turn makes",
        "look for turns that the export lost or moved",
    ),
    (
        "TOOL_CALL_WITHOUT_RESULT",
        "Tool calls without a result, in runs that go on after them",
        "look for turns that the export lost or moved",
    ),
];

/// The counts of one row.
struct Run<'a> {
    id: &'a str,
    turns: usize,
    errors: usize,
    tokens: usize,
    tool_tokens: usize,
    flaws: [usize; 4],
}

/// `None` when no row holds a trajectory.
pub(super) fn audit(
    rows: &[Row],
    model: Option<&ModelSpec>,
) -> Result<Option<(TrajectoryAudit, Vec<DoctorFinding>)>> {
    let tokenizer = model.map(tokenizer).transpose()?.flatten();
    let tokens = |text: &str| -> Result<usize> {
        Ok(match &tokenizer {
            _ if text.trim().is_empty() => 0,
            Some(t) => t.encode(text, false).map_err(|e| anyhow::anyhow!(e))?.len(),
            None => estimate_tokens(text),
        })
    };
    let runs = rows
        .par_iter()
        .filter_map(|row| Some((&row.item.id, read_trajectory(&row.item.state)?)))
        .map(|(id, turns)| {
            let (strays, unanswered) = unmatched(&turns);
            let count = |has: fn(&Turn) -> bool| turns.iter().filter(|t| has(t)).count();
            let mut run = Run {
                id,
                turns: turns.len(),
                errors: count(|t| t.error),
                tokens: 0,
                tool_tokens: 0,
                flaws: [count(is_empty), count(is_cut), strays, unanswered],
            };
            for part in turns.iter().flat_map(|t| &t.parts) {
                run.tokens += match part {
                    Part::Text(text) => tokens(text)?,
                    Part::Call(name, args) => tokens(name)? + tokens(args)?,
                    Part::Output(text) => {
                        let n = tokens(text)?;
                        run.tool_tokens += n;
                        n
                    }
                };
            }
            Ok(run)
        })
        .collect::<Result<Vec<Run>>>()?;
    if runs.is_empty() {
        return Ok(None);
    }

    let sum = |of: fn(&Run) -> usize| runs.iter().map(of).sum::<usize>();
    let share = |part: usize, whole: usize| part as f64 / whole.max(1) as f64;
    let mut lengths: Vec<usize> = runs.iter().map(|r| r.turns).collect();
    lengths.sort_unstable();
    let turns = sum(|r| r.turns);
    let audit = TrajectoryAudit {
        rows: runs.len(),
        turns,
        turns_p50: percentile(&lengths, 0.5),
        turns_p95: percentile(&lengths, 0.95),
        turns_max: percentile(&lengths, 1.0),
        tool_output_share: share(sum(|r| r.tool_tokens), sum(|r| r.tokens)),
        error_rate: share(sum(|r| r.errors), turns),
        empty_turns: sum(|r| r.flaws[0]),
        cut_turns: sum(|r| r.flaws[1]),
        results_without_call: sum(|r| r.flaws[2]),
        calls_without_result: sum(|r| r.flaws[3]),
    };
    let mut findings = Vec::new();
    for (flaw, (code, what, remedy)) in FLAWS.into_iter().enumerate() {
        let found: Vec<&Run> = runs.iter().filter(|r| r.flaws[flaw] > 0).collect();
        if !found.is_empty() {
            let n: usize = found.iter().map(|r| r.flaws[flaw]).sum();
            let ids = first_five(found.iter().map(|r| r.id));
            let message = format!("{what} ({n} in all)");
            findings.push(finding(code, Warn, found.len(), message, remedy, ids));
        }
    }
    Ok(Some((audit, findings)))
}

/// A tool can return nothing, so its turn is not empty.
fn is_empty(turn: &Turn) -> bool {
    let blank = |part: &Part| match part {
        // A step of thought and action has these names in front of its text.
        Part::Text(s) | Part::Output(s) => ["", "thought:", "action:"].contains(&s.trim()),
        Part::Call(..) => false,
    };
    turn.role != "tool" && !turn.error && turn.parts.iter().all(blank)
}

fn is_cut(turn: &Turn) -> bool {
    turn.at_token_limit
        || turn.parts.iter().any(|part| match part {
            Part::Text(text) | Part::Output(text) => has_cut_note(text),
            Part::Call(_, args) => {
                args.trim_start().starts_with(['{', '['])
                    && serde_json::from_str::<IgnoredAny>(args).is_err_and(|e| e.is_eof())
            }
        })
}

/// Whether a program left a note where it cut the text: `[120 lines truncated]`,
/// `<response clipped>`, or the `…[80 chars cut]…` of `--max-tool-chars`.
// ponytail: these words in one pair of `[]` or `<>` only. Another agent's note needs its word here.
fn has_cut_note(text: &str) -> bool {
    // Between the bracket and the word, these belong to code: `<p class="truncated">`, `[is_truncated]`.
    const ENDS: [char; 9] = ['[', ']', '<', '>', '"', '\'', '=', '_', '\n'];
    let text = text.to_lowercase();
    ["truncated", "clipped", "omitted", "chars cut"]
        .iter()
        .flat_map(|word| text.match_indices(word))
        .any(|(at, word)| {
            let (before, after) = (&text[..at], &text[at + word.len()..]);
            let open = before.rfind(ENDS).map(|i| before.as_bytes()[i]);
            let close = after.find(ENDS).map(|i| after.as_bytes()[i]);
            matches!(
                (open, close),
                (Some(b'['), Some(b']')) | (Some(b'<'), Some(b'>'))
            )
        })
}

/// The number of tool results whose call no earlier turn makes, and of calls without a result.
fn unmatched(turns: &[Turn]) -> (usize, usize) {
    let mut strays = 0;
    let mut known = HashSet::new();
    // The calls that wait for their result, the oldest first.
    let mut open: Vec<&String> = Vec::new();
    for (i, turn) in turns.iter().enumerate() {
        known.extend(&turn.calls);
        // A run can end with a call such as `submit`, and one step can hold a call and its output.
        let has_output = turn.parts.iter().any(|p| matches!(p, Part::Output(_)));
        if i + 1 < turns.len() && !has_output {
            open.extend(&turn.calls);
        }
        for id in &turn.results {
            strays += usize::from(!known.contains(id));
            open.retain(|call| *call != id);
        }
        // A result without an id belongs to the oldest call.
        if turn.role == "tool" && turn.results.is_empty() && !open.is_empty() {
            open.remove(0);
        }
    }
    (strays, open.len())
}
