use std::collections::BTreeMap;

use crate::datasource::DataItem;
use crate::engine::eval::{InvalidLabel, QuestionJudge};
use crate::engine::probe::choice_labels;
use crate::model::{DecisionAnswer, Question, QuestionType};
use crate::ui::clean;

/// The lowest probability that a log loss takes. Answers give probabilities with 4 decimals, so a 0
/// means less than this. The loss charges 9.9 nats for it. A floor of 1e-12 would charge 27.6 nats,
/// for digits that the answer does not have.
pub const P_FLOOR: f64 = 5e-5;

/// Calculate Expected Calibration Error (ECE) across confidence bins.
/// Formula: ECE = \sum_{b=1}^B \frac{|B_b|}{N} | acc(B_b) - conf(B_b) |
pub fn calculate_ece(confidences: &[f64], correctness: &[bool], bins: usize) -> f64 {
    if confidences.is_empty() || confidences.len() != correctness.len() {
        return 0.0;
    }

    let n = confidences.len() as f64;
    let mut ece = 0.0;

    for b in 0..bins {
        let lo = b as f64 / bins as f64;
        let hi = (b + 1) as f64 / bins as f64;

        let mut bin_count = 0;
        let mut bin_correct = 0;
        let mut bin_conf_sum = 0.0;

        for (&conf, &corr) in confidences.iter().zip(correctness.iter()) {
            let in_bin = if b == bins - 1 {
                conf >= lo && conf <= hi
            } else {
                conf >= lo && conf < hi
            };

            if in_bin {
                bin_count += 1;
                bin_conf_sum += conf;
                if corr {
                    bin_correct += 1;
                }
            }
        }

        if bin_count > 0 {
            let acc = bin_correct as f64 / bin_count as f64;
            let avg_conf = bin_conf_sum / bin_count as f64;
            let weight = bin_count as f64 / n;
            ece += weight * (acc - avg_conf).abs();
        }
    }

    ece
}

/// Winning predicted probability for top-label calibration (ECE).
///
/// Uses the predicted option probability (`p_win` for `Choice`, accounting for `cost_weights`;
/// `max(p, 1 - p)` for `Noul`; and the probability of the rounded ordinal level for `Score`)
/// rather than heuristic negentropy/chance-adjusted confidence.
pub fn winning_probability(answer: &DecisionAnswer) -> f64 {
    match answer.qtype {
        QuestionType::Choice => {
            if let Some(choice) = answer.choice.as_deref()
                && let Some(p) = answer.probabilities.get(choice).copied().or_else(|| {
                    answer
                        .probabilities
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case(choice))
                        .map(|(_, &v)| v)
                })
            {
                return p.clamp(0.0, 1.0);
            }
            answer
                .probabilities
                .values()
                .copied()
                .fold(0.0, f64::max)
                .clamp(0.0, 1.0)
        }
        QuestionType::Noul => {
            let p = answer.noul.unwrap_or(0.5);
            p.max(1.0 - p).clamp(0.0, 1.0)
        }
        QuestionType::Score => {
            if let Some(s) = answer.score {
                let rounded_key = format!("{}", s.round() as i64);
                if let Some(&p) = answer.probabilities.get(&rounded_key) {
                    return p.clamp(0.0, 1.0);
                }
            }
            answer
                .probabilities
                .values()
                .copied()
                .fold(0.0, f64::max)
                .clamp(0.0, 1.0)
        }
    }
}

/// Parse a `Noul` label: a boolean, `true`/`false`, `yes`/`no`, `t`/`f`, or `y`/`n` in any case, or
/// the number 1 or 0. The number can be a float or text, since a CSV column holds `1.0`. Any other
/// value, such as a soft label of 0.2, says neither yes nor no.
pub fn parse_noul_ground_truth(val: &serde_json::Value) -> Option<bool> {
    if let Some(b) = val.as_bool() {
        return Some(b);
    }
    let word = val.as_str().map(|s| s.trim().to_ascii_lowercase());
    match word.as_deref() {
        Some("true" | "yes" | "t" | "y") => return Some(true),
        Some("false" | "no" | "f" | "n") => return Some(false),
        _ => {}
    }
    match parse_score_ground_truth(val)? {
        1.0 => Some(true),
        0.0 => Some(false),
        _ => None,
    }
}

/// Parse a `Score` label: a finite number, or text that holds one.
pub fn parse_score_ground_truth(val: &serde_json::Value) -> Option<f64> {
    val.as_f64()
        .or_else(|| val.as_str()?.trim().parse().ok())
        .filter(|n: &f64| n.is_finite())
}

/// Whether `val` is a label for a question of this type. A null, an empty CSV cell, or a soft yes/no
/// label is not: the question is unlabelled, and scoring must leave it out rather than read it as
/// `false`, 0, or a wrong answer.
pub fn is_ground_truth_for(qtype: QuestionType, val: &serde_json::Value) -> bool {
    match qtype {
        QuestionType::Choice => {
            val.is_array() || val.as_str().is_some_and(|s| !s.trim().is_empty())
        }
        QuestionType::Score => parse_score_ground_truth(val).is_some(),
        QuestionType::Noul => parse_noul_ground_truth(val).is_some(),
    }
}

/// Extract normalized, sorted, deduplicated lowercase label strings when `val` is a JSON array.
pub fn extract_multi_label_targets(val: &serde_json::Value) -> Option<Vec<String>> {
    let arr = val.as_array()?;
    let mut out: Vec<String> = arr
        .iter()
        .filter_map(|v| match v {
            serde_json::Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_lowercase()),
            serde_json::Value::Number(n) => Some(n.to_string()),
            serde_json::Value::Bool(b) => Some(b.to_string()),
            _ => None,
        })
        .collect();
    out.sort();
    out.dedup();
    Some(out)
}

/// The labels that a `Choice` answer selects, in the form of [`extract_multi_label_targets`], so an
/// exact match is `==`.
pub fn predicted_label_set(ans: &DecisionAnswer) -> Vec<String> {
    let mut out: Vec<String> = match (&ans.selected_labels, &ans.choice) {
        (Some(selected), _) => selected.iter().map(|s| s.trim().to_lowercase()).collect(),
        (None, choice) => choice.iter().map(|c| c.trim().to_lowercase()).collect(),
    };
    out.sort();
    out.dedup();
    out
}

/// Resolves the ground-truth value for a specific question from the item's ground-truth map.
/// If an exact key exists (e.g. "department"), it is returned.
/// If only a "default" key exists (e.g. from a single-column CSV "target"):
/// - In a 1-question schema, it is used directly.
/// - In a multi-question schema, it is only matched to a question whose schema type and options
///   are compatible with the value, avoiding false zero-accuracy or spurious evaluations on unrelated questions.
pub fn resolve_ground_truth_for_question<'a>(
    gt_map: Option<&'a BTreeMap<String, serde_json::Value>>,
    qid: &str,
    question: &Question,
    total_questions: usize,
) -> Option<&'a serde_json::Value> {
    let map = gt_map?;
    if let Some(val) = map.get(qid).or_else(|| map.get(&qid.to_ascii_lowercase())) {
        return Some(val);
    }
    let default_val = map.get("default")?;
    if total_questions == 1 {
        return Some(default_val);
    }
    match question.qtype {
        QuestionType::Choice => {
            // The whole label too: it can hold a colon itself, such as `api:billing`.
            let names = [choice_labels(question), question.render_options()].concat();
            let option_matches = |target_str: &str| {
                names.iter().any(|name| {
                    let first = name.split(':').next().unwrap_or(name).trim();
                    first.eq_ignore_ascii_case(target_str) || name.eq_ignore_ascii_case(target_str)
                })
            };
            match default_val {
                serde_json::Value::String(s) if option_matches(s) => Some(default_val),
                serde_json::Value::Array(arr)
                    if !arr.is_empty()
                        && arr.iter().all(|v| v.as_str().is_some_and(option_matches)) =>
                {
                    Some(default_val)
                }
                _ => None,
            }
        }
        QuestionType::Score => parse_score_ground_truth(default_val).map(|_| default_val),
        QuestionType::Noul => parse_noul_ground_truth(default_val).map(|_| default_val),
    }
}

/// For [`has_label_sets`]: when to ask a stock model for sets, to compare it with a model that serves
/// them. It gives one label or a set, as it is asked. Asked for sets, it is wrong on many rows of one
/// label, so it is right more often only from about half on.
pub const SETS_FOR_STOCK: usize = 2;

/// For [`has_label_sets`]: when a fine-tune learns sets. Fewer can be mistakes in the labels.
pub const SETS_FOR_FINETUNE: usize = 20;

/// Whether the gold labels are sets: at least 1 in `one_in` of those of the `choice` questions names
/// more than one option, or none. A model answers all questions in one form, so they count together.
pub fn has_label_sets<'a>(
    items: impl IntoIterator<Item = &'a DataItem>,
    questions: &BTreeMap<String, Question>,
    one_in: usize,
) -> bool {
    let choices = questions
        .iter()
        .filter(|(_, q)| q.qtype == QuestionType::Choice)
        .map(|(qid, q)| (qid, q, QuestionJudge::new(qid, q, &BTreeMap::new())));
    let choices: Vec<_> = choices.collect();
    let (mut sets, mut labelled) = (0, 0);
    for item in items {
        for (qid, q, judge) in &choices {
            let gold = item.ground_truth.as_ref();
            let gold = resolve_ground_truth_for_question(gold, qid, q, questions.len());
            if let Ok(Some(gold)) = judge.gold(gold) {
                labelled += 1;
                sets += usize::from(gold.labels.len() != 1);
            }
        }
    }
    sets > 0 && sets * one_in >= labelled
}

/// Cohen's kappa of the labels that two raters gave to the same items: 1 when they always agree,
/// and 0 when they agree as often as by chance.
pub(crate) fn cohens_kappa(pairs: &[(String, String)]) -> f64 {
    let n = pairs.len() as f64;
    let (mut first, mut second) = (BTreeMap::new(), BTreeMap::new());
    for (a, b) in pairs {
        *first.entry(a).or_insert(0.0) += 1.0 / n;
        *second.entry(b).or_insert(0.0) += 1.0 / n;
    }
    let observed = pairs.iter().filter(|(a, b)| a == b).count() as f64 / n;
    let chance: f64 = first
        .iter()
        .map(|(label, share)| share * second.get(label).unwrap_or(&0.0))
        .sum();
    // Both gave one and the same label throughout.
    if 1.0 - chance < 1e-9 {
        return 1.0;
    }
    (observed - chance) / (1.0 - chance)
}

/// One sentence about the gold labels that the schema does not have. No metric counts their answers.
/// `None` without any.
pub fn label_warning(invalid: &[InvalidLabel]) -> Option<String> {
    let first = invalid.first()?;
    Some(clean(&format!(
        "{} gold labels are not in the schema, and their answers are not judged. The first: {first}.",
        invalid.len()
    )))
}

/// Deterministic 64-bit FNV-1a hash function.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325u64, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x100000001b3)
    })
}

/// Format current system time as an ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn format_utc_iso8601() -> String {
    format_utc_secs(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
    )
}

/// `secs` since the Unix epoch as an RFC 3339 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`).
pub fn format_utc_secs(secs: u64) -> String {
    let s = secs % 60;
    let m = (secs / 60) % 60;
    let h = (secs / 3600) % 24;
    let z = (secs / 86400) as i64 + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let mo = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if mo <= 2 { y + 1 } else { y };
    format!("{year:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}Z")
}

/// Days from the Unix epoch to a date, the inverse of [`format_utc_secs`]. Month 13 is the January
/// of the next year.
pub(crate) fn unix_days(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let yoe = y.rem_euclid(400);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    y.div_euclid(400) * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

/// A time in a data set, as milliseconds since the Unix epoch, and whether it names its offset. It is
/// RFC 3339, `YYYY-MM-DD`, or Unix seconds or milliseconds. Without an offset it is taken as UTC, so
/// it cannot be compared with a time that has one.
pub(crate) fn parse_time_ms(value: &serde_json::Value) -> Option<(i64, bool)> {
    let unix = |n: f64| {
        // In seconds this is the year 5138, and in milliseconds 1973.
        let ms = if n.abs() < 1e11 { n * 1000.0 } else { n };
        (ms.abs() < 1e14).then_some((ms.round() as i64, true))
    };
    let text = match value {
        serde_json::Value::Number(n) => return unix(n.as_f64()?),
        serde_json::Value::String(s) => s.trim(),
        _ => return None,
    };
    if let Ok(n) = text.parse() {
        return unix(n);
    }
    let number = |from: usize, to: usize| -> Option<i64> {
        let digits = text.get(from..to)?;
        let is_number = digits.bytes().all(|b| b.is_ascii_digit());
        is_number.then(|| digits.parse().ok())?
    };
    let is = |at: usize, marks: &str| text.get(at..=at).is_some_and(|c| marks.contains(c));

    let (y, m, d) = (number(0, 4)?, number(5, 7)?, number(8, 10)?);
    let in_month = d >= 1 && unix_days(y, m, d) < unix_days(y, m + 1, 1);
    if !(is(4, "-") && is(7, "-") && (1..=12).contains(&m) && in_month) {
        return None;
    }
    let midnight = unix_days(y, m, d) * 86_400_000;
    if text.len() == 10 {
        return Some((midnight, false));
    }
    let (h, min, s) = (number(11, 13)?, number(14, 16)?, number(17, 19)?);
    if !(is(10, "Tt ") && is(13, ":") && is(16, ":") && h < 24 && min < 60 && s <= 60) {
        return None;
    }
    let rest = text.get(19..)?;
    let (fraction, offset) = match rest.strip_prefix('.') {
        Some(f) => f.split_at(f.find(|c: char| !c.is_ascii_digit()).unwrap_or(f.len())),
        None => ("", rest),
    };
    let ms: i64 = format!("{fraction:0<3}")[..3].parse().ok()?;
    let minutes = match offset.strip_prefix(['+', '-']) {
        None if matches!(offset, "" | "Z" | "z") => 0,
        None => return None,
        Some(hhmm) => {
            // Postgres writes `+00` for `+00:00`.
            let hhmm = hhmm.replacen(':', "", 1);
            let is_offset = matches!(hhmm.len(), 2 | 4) && hhmm.bytes().all(|b| b.is_ascii_digit());
            let hhmm: i64 = is_offset.then(|| format!("{hhmm:0<4}").parse().ok())??;
            let minutes = hhmm / 100 * 60 + hhmm % 100;
            if offset.starts_with('-') {
                -minutes
            } else {
                minutes
            }
        }
    };
    let seconds = (h * 60 + min - minutes) * 60 + s;
    Some((midnight + seconds * 1000 + ms, !offset.is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn utc_timestamps_are_rfc3339() {
        assert_eq!(format_utc_secs(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc_secs(1_797_621_262), "2026-12-18T19:14:22Z");
        assert_eq!(format_utc_secs(1_709_251_199), "2024-02-29T23:59:59Z");
        assert_eq!(format_utc_secs(951_868_800), "2000-03-01T00:00:00Z");
    }

    #[test]
    fn a_data_set_can_write_its_times_in_several_forms() {
        let ms = 1_709_251_199_000;
        for (value, at) in [
            (json!("2024-02-29T23:59:59Z"), Some((ms, true))),
            (json!(" 2024-02-29 23:59:59+00 "), Some((ms, true))),
            (
                json!("2024-03-01t01:29:59.0419+01:30"),
                Some((ms + 41, true)),
            ),
            (json!("2024-02-29T15:59:59-0800"), Some((ms, true))),
            (json!("1969-12-31T23:59:59.5Z"), Some((-500, true))),
            (json!(1_709_251_199), Some((ms, true))),
            (json!(1_709_251_199.5), Some((ms + 500, true))),
            (json!("1709251199000"), Some((ms, true))),
            (json!("2024-02-29 23:59:59"), Some((ms, false))),
            (json!("2024-02-29"), Some((1_709_164_800_000, false))),
            // Microseconds, which would be the year 56134.
            (json!(1_709_251_199_000_000_i64), None),
            (json!("2023-02-29"), None),
            (json!("2024-13-01"), None),
            (json!("2024-02-29T24:00:00Z"), None),
            (json!("2024-02-29T23:59:59 PST"), None),
            (json!("2024-02-29T23:59"), None),
            (json!("29.02.2024"), None),
            (json!("2024-02-2é"), None),
            (json!("NaN"), None),
            (json!(""), None),
            (json!(true), None),
        ] {
            assert_eq!(parse_time_ms(&value), at, "{value}");
        }
    }

    #[test]
    fn test_perfect_ece() {
        let confs = vec![1.0, 1.0, 0.5, 0.5];
        let correct = vec![true, true, true, false];
        let ece = calculate_ece(&confs, &correct, 10);
        assert!(ece < 0.01);
    }

    #[test]
    fn test_resolve_ground_truth_for_question() {
        let q_choice = Question::new_choice(
            "Department",
            vec!["billing".to_string(), "tech".to_string()],
        );
        let q_score = Question::new_score("Urgency", vec!["low".to_string(), "high".to_string()]);

        let mut gt = BTreeMap::new();
        gt.insert("default".to_string(), serde_json::json!("billing"));

        // Multi-question schema: "billing" matches dept, but NOT urgency
        assert_eq!(
            resolve_ground_truth_for_question(Some(&gt), "dept", &q_choice, 2),
            Some(&serde_json::json!("billing"))
        );
        assert_eq!(
            resolve_ground_truth_for_question(Some(&gt), "urgency", &q_score, 2),
            None
        );

        // Single-question schema: fallback matches directly
        assert_eq!(
            resolve_ground_truth_for_question(Some(&gt), "dept", &q_choice, 1),
            Some(&serde_json::json!("billing"))
        );

        // A label that holds a colon itself.
        let q_choice = serde_json::json!({"type": "choice", "instructions": "Team",
            "criteria": {"api:billing": "Invoices", "api:limits": "Quotas"}});
        let q_choice: Question = serde_json::from_value(q_choice).unwrap();
        gt.insert("default".to_string(), serde_json::json!("api:limits"));
        assert_eq!(
            resolve_ground_truth_for_question(Some(&gt), "team", &q_choice, 2),
            Some(&serde_json::json!("api:limits"))
        );
    }
}
