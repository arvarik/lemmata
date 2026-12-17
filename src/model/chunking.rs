use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;

use crate::datasource::EvidenceUnit;
use crate::engine::classifier::confidence_from_probs;
use crate::model::{Evidence, estimate_tokens};

/// Context window adaptation strategy for documents exceeding a checkpoint's token limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ChunkStrategy {
    #[default]
    TruncatePrefix,
    HeadTail,
    SlidingWindow,
}

impl ChunkStrategy {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::TruncatePrefix => "truncate-prefix",
            Self::HeadTail => "head-tail",
            Self::SlidingWindow => "sliding-window",
        }
    }
}

impl fmt::Display for ChunkStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

impl FromStr for ChunkStrategy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_lowercase().as_str() {
            "truncate" | "prefix" | "truncate-prefix" | "truncate_prefix" => {
                Ok(Self::TruncatePrefix)
            }
            "head-tail" | "head_tail" | "headtail" => Ok(Self::HeadTail),
            "sliding" | "sliding-window" | "sliding_window" | "window" => Ok(Self::SlidingWindow),
            other => Err(format!(
                "Invalid chunk strategy '{}'. Options: truncate-prefix, head-tail, sliding-window",
                other
            )),
        }
    }
}

fn word_byte_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if let Some(s) = start.take() {
                spans.push((s, idx));
            }
        } else if start.is_none() {
            start = Some(idx);
        }
    }
    if let Some(s) = start {
        spans.push((s, text.len()));
    }
    spans
}

/// Adapt `text` into one or more chunks fitting within `ctx_window` tokens according to `strategy`.
pub fn chunk_text_for_window<'a>(
    text: &'a str,
    ctx_window: usize,
    strategy: ChunkStrategy,
) -> Vec<Cow<'a, str>> {
    if estimate_tokens(text) <= ctx_window {
        return vec![Cow::Borrowed(text)];
    }

    let spans = word_byte_spans(text);
    if spans.len() <= 4 {
        let char_indices: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        let total_chars = char_indices.len();
        let max_chars = ctx_window.max(4).min(total_chars);
        if max_chars >= total_chars {
            return vec![Cow::Borrowed(text)];
        }
        return match strategy {
            ChunkStrategy::TruncatePrefix => {
                let end_byte = char_indices[max_chars];
                vec![Cow::Borrowed(&text[..end_byte])]
            }
            ChunkStrategy::HeadTail => {
                let head_chars = (max_chars / 4).max(1);
                let tail_chars = max_chars.saturating_sub(head_chars + 1).max(1);
                let head_end = char_indices[head_chars.min(total_chars - 1)];
                let tail_start = char_indices[total_chars.saturating_sub(tail_chars)];
                vec![Cow::Owned(format!(
                    "{} ... {}",
                    &text[..head_end],
                    &text[tail_start..]
                ))]
            }
            ChunkStrategy::SlidingWindow => {
                let stride = (max_chars * 2 / 3).max(1);
                let mut windows = Vec::new();
                let mut start_char = 0usize;
                while start_char < total_chars {
                    let end_char = (start_char + max_chars).min(total_chars);
                    let start_byte = char_indices[start_char];
                    let end_byte = if end_char == total_chars {
                        text.len()
                    } else {
                        char_indices[end_char]
                    };
                    windows.push(Cow::Borrowed(&text[start_byte..end_byte]));
                    if end_char == total_chars {
                        break;
                    }
                    start_char += stride;
                }
                windows
            }
        };
    }

    let max_words = (ctx_window.saturating_sub(1) * 3 / 4)
        .min(spans.len().saturating_sub(1))
        .max(4);

    match strategy {
        ChunkStrategy::TruncatePrefix => {
            let end_byte = spans[max_words - 1].1;
            vec![Cow::Borrowed(&text[..end_byte])]
        }
        ChunkStrategy::HeadTail => {
            let head_words = (max_words / 4).max(1);
            let tail_words = max_words.saturating_sub(head_words + 1).max(1);
            let head_end = spans[head_words - 1].1;
            let tail_start = spans[spans.len() - tail_words].0;
            vec![Cow::Owned(format!(
                "{} ... {}",
                &text[..head_end],
                &text[tail_start..]
            ))]
        }
        ChunkStrategy::SlidingWindow => {
            let stride = (max_words * 2 / 3).max(1);
            let mut windows = Vec::new();
            let mut start_word = 0usize;
            while start_word < spans.len() {
                let end_word = (start_word + max_words).min(spans.len());
                let start_byte = spans[start_word].0;
                let end_byte = spans[end_word - 1].1;
                windows.push(Cow::Borrowed(&text[start_byte..end_byte]));
                if end_word == spans.len() {
                    break;
                }
                start_word += stride;
            }
            windows
        }
    }
}

/// Pool option logits across multiple sliding windows using softmax negentropy confidence weighting.
pub fn pool_window_logits(window_logits: &[Vec<f64>]) -> Vec<f64> {
    if window_logits.is_empty() {
        return Vec::new();
    }
    if window_logits.len() == 1 {
        return window_logits[0].clone();
    }

    let k = window_logits[0].len();
    if k == 0 {
        return Vec::new();
    }

    let weights = window_weights(window_logits);
    // The first window with the highest weight.
    let best_idx = (0..weights.len()).fold(0, |b, w| if weights[w] > weights[b] { w } else { b });
    let normalized_windows: Vec<Vec<f64>> = window_logits
        .iter()
        .map(|logits| {
            let max_z = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let min_z = logits.iter().cloned().fold(f64::INFINITY, f64::min);
            // ponytail: bound per-window logit span so a verbose preamble never dwarfs a concise tail incident
            let span = (max_z - min_z).max(1e-6);
            let scale = if span > 4.5 { 4.5 / span } else { 1.0 };
            logits
                .iter()
                .map(|&z| min_z + (z - min_z) * scale)
                .collect()
        })
        .collect();

    let weight_sum: f64 = weights.iter().sum::<f64>().max(1e-9);
    (0..k)
        .map(|i| {
            let weighted_mean: f64 = normalized_windows
                .iter()
                .zip(weights.iter())
                .map(|(w_logits, &w)| w_logits.get(i).copied().unwrap_or(0.0) * w)
                .sum::<f64>()
                / weight_sum;
            let best_val = normalized_windows[best_idx].get(i).copied().unwrap_or(0.0);
            0.85 * best_val + 0.15 * weighted_mean
        })
        .collect()
}

/// Each window's weight in [`pool_window_logits`]: the square of its softmax confidence, times a
/// recency factor that grows from 1 at the first window to 1.5 at the last, plus 1e-6.
pub fn window_weights(window_logits: &[Vec<f64>]) -> Vec<f64> {
    let n = window_logits.len();
    window_logits
        .iter()
        .enumerate()
        .map(|(w_idx, logits)| {
            let k = logits.len();
            let max_z = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let exp_sum: f64 = logits.iter().map(|&z| (z - max_z).exp()).sum();
            let probs: Vec<f64> = if exp_sum > 0.0 {
                logits
                    .iter()
                    .map(|&z| (z - max_z).exp() / exp_sum)
                    .collect()
            } else {
                vec![1.0 / k as f64; k]
            };
            let tail_recency = if n > 1 {
                1.0 + 0.5 * (w_idx as f64 / (n - 1) as f64)
            } else {
                1.0
            };
            confidence_from_probs(&probs).powi(2) * tail_recency + 1e-6
        })
        .collect()
}

/// Evidence for option logits pooled from several windows: each window's byte span, its share of
/// the pooling `weights`, and its margin for the top option of `pooled` (the first, on ties). One
/// window, or no options, gives none.
pub fn window_evidence(
    window_logits: &[Vec<f64>],
    spans: &[[usize; 2]],
    weights: &[f64],
    pooled: &[f64],
) -> Vec<Evidence> {
    let winner = (0..pooled.len()).reduce(|b, j| if pooled[j] > pooled[b] { j } else { b });
    let Some(winner) = winner.filter(|_| window_logits.len() > 1) else {
        return Vec::new();
    };
    let total: f64 = weights.iter().sum();
    window_logits
        .iter()
        .zip(spans)
        .zip(weights)
        .enumerate()
        .map(|(window_idx, ((z, &char_span), &weight))| {
            let others = z.iter().enumerate().filter(|&(j, _)| j != winner);
            let runner_up = others.map(|(_, &v)| v).fold(f64::NEG_INFINITY, f64::max);
            Evidence {
                window_idx,
                turn_ids: Vec::new(),
                char_span,
                weight: weight / total,
                // A lone option has nothing to beat.
                margin_delta: if runner_up.is_finite() {
                    z[winner] - runner_up
                } else {
                    0.0
                },
                excerpt: String::new(),
            }
        })
        .collect()
}

/// An answer's evidence from its windows' [`window_evidence`]: the three with the highest weight
/// (ties keep window order; a window without weight is left out), each with the ids of the
/// `units` it overlaps and an excerpt of `text`, the state text the spans index. Weights and
/// margins are rounded to 4 decimals like the answer's other numbers. No windows give `None`.
pub fn top_evidence(
    mut windows: Vec<Evidence>,
    text: &str,
    units: &[EvidenceUnit],
) -> Option<Vec<Evidence>> {
    windows.retain(|e| e.weight > 0.0);
    windows.sort_by(|a, b| b.weight.total_cmp(&a.weight));
    windows.truncate(3);
    for e in &mut windows {
        let [start, end] = e.char_span;
        let inside = || {
            units
                .iter()
                .filter(move |u| (start..end).contains(&u.char_span[0]))
        };
        // The likeliest cause: the last error that starts in the window, else its first turn.
        let cause = inside()
            .filter(|u| u.error)
            .max_by_key(|u| u.char_span[0])
            .or_else(|| inside().min_by_key(|u| u.char_span[0]));
        let from = cause.map_or(start, |u| u.char_span[0]);
        // A unit span off the text's character boundaries falls back to the window's start.
        let quote = text.get(from..end).or_else(|| text.get(start..end));
        e.excerpt = quote.unwrap_or_default().chars().take(160).collect();
        e.turn_ids = units
            .iter()
            .filter(|u| u.char_span[0] < end && start < u.char_span[1])
            .map(|u| u.id.clone())
            .collect();
        e.weight = (e.weight * 1e4).round() / 1e4;
        e.margin_delta = (e.margin_delta * 1e4).round() / 1e4;
    }
    (!windows.is_empty()).then_some(windows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_weights_favour_confident_and_later_windows() {
        let w = window_weights(&[vec![0.0, 0.0], vec![4.0, -4.0], vec![4.0, -4.0]]);
        assert_eq!(w[0], 1e-6, "a uniform window has no confidence");
        // The same logits one window later: the recency factor grows from 1.25 to 1.5.
        assert!(((w[2] - 1e-6) / (w[1] - 1e-6) - 1.5 / 1.25).abs() < 1e-12);
    }

    #[test]
    fn window_evidence_shares_the_pooling_weight_and_scores_each_margin() {
        let windows = vec![
            vec![2.0, 0.0, -1.0],
            vec![0.0, 3.0, 0.5],
            vec![0.1, 0.2, 0.0],
        ];
        let spans = [[0, 50], [30, 90], [70, 120]];
        let pooled = pool_window_logits(&windows);
        let weights = window_weights(&windows);
        // The confident second window dominates the pooling, so its option wins.
        assert!(pooled[1] > pooled[0] && pooled[1] > pooled[2], "{pooled:?}");

        let ev = window_evidence(&windows, &spans, &weights, &pooled);
        assert_eq!(ev.len(), 3);
        let total: f64 = weights.iter().sum();
        for (i, e) in ev.iter().enumerate() {
            assert_eq!((e.window_idx, e.char_span), (i, spans[i]));
            assert_eq!(e.weight, weights[i] / total);
            assert!(e.turn_ids.is_empty() && e.excerpt.is_empty());
        }
        assert!((ev.iter().map(|e| e.weight).sum::<f64>() - 1.0).abs() < 1e-12);
        // Each window's logit for the winner minus its best other option.
        let margins: Vec<f64> = ev.iter().map(|e| e.margin_delta).collect();
        assert_eq!(margins, [0.0 - 2.0, 3.0 - 0.5, 0.2 - 0.1]);

        // One window, or no options: nothing to attribute.
        let one = window_evidence(&windows[..1], &spans[..1], &weights[..1], &windows[0]);
        assert!(one.is_empty());
        assert!(window_evidence(&[vec![], vec![]], &spans[..2], &[1.0, 1.0], &[]).is_empty());
    }

    /// `task: fix`, then four turns; T02 and T04 carry errors.
    fn trajectory() -> (String, Vec<EvidenceUnit>) {
        let turns = [
            ("T01", false, "[T01 USER] Tests fail"),
            ("T02", true, "[T02 TOOL:bash ERR] AssertionError: 500"),
            ("T03", false, "[T03 ASSISTANT] Retrying"),
            ("T04", true, "[T04 TOOL:bash ERR] Timeout"),
        ];
        let mut text = String::from("task: fix\n\n");
        let mut units = Vec::new();
        for (id, error, turn) in turns {
            let start = text.len();
            text.push_str(turn);
            units.push(EvidenceUnit {
                id: id.into(),
                label: None,
                error,
                char_span: [start, text.len()],
            });
            text.push_str("\n\n");
        }
        (text, units)
    }

    fn window(window_idx: usize, char_span: [usize; 2], weight: f64) -> Evidence {
        Evidence {
            window_idx,
            turn_ids: Vec::new(),
            char_span,
            weight,
            margin_delta: 1.234567,
            excerpt: String::new(),
        }
    }

    #[test]
    fn top_evidence_keeps_the_heaviest_windows_with_their_turns_and_an_excerpt() {
        let (text, units) = trajectory();
        let [t1, t2, _, t4] = [0, 1, 2, 3].map(|i| units[i].char_span);
        let windows = vec![
            window(0, [0, t4[0] + 5], 0.3),
            window(1, [t2[0] + 3, t4[0]], 0.40000004),
            window(2, [t1[0] + 2, t1[1] - 2], 0.15),
            window(3, [t4[0] - 2, text.len()], 0.15),
        ];
        let top = top_evidence(windows, &text, &units).unwrap();
        // By weight; the tie keeps window order, and only three stay.
        let order: Vec<usize> = top.iter().map(|e| e.window_idx).collect();
        assert_eq!(order, [1, 0, 2]);
        let turns: Vec<String> = top.iter().map(|e| e.turn_ids.join(",")).collect();
        assert_eq!(turns, ["T02,T03", "T01,T02,T03,T04", "T01"]);
        // Rounded to 4 decimals, like the answer's other numbers.
        assert_eq!((top[0].weight, top[0].margin_delta), (0.4, 1.2346));
        // Window 1 starts inside T02, so T03 is the first unit that starts in it, and the
        // window ends where T04 starts.
        assert_eq!(top[0].excerpt, "[T03 ASSISTANT] Retrying\n\n");
        // Window 0 holds two error units: the last one, cut at the window's end.
        assert_eq!(top[1].excerpt, "[T04 ");
        // No unit starts in window 2: it quotes itself.
        assert_eq!(top[2].excerpt, &text[t1[0] + 2..t1[1] - 2]);

        assert_eq!(top_evidence(Vec::new(), &text, &units), None);
        // A window without weight (max pooling took nothing from it) is no evidence.
        let unweighed = vec![window(0, [0, 9], 1.0), window(1, [5, 20], 0.0)];
        let top = top_evidence(unweighed, &text, &units).unwrap();
        assert_eq!(top.iter().map(|e| e.window_idx).collect::<Vec<_>>(), [0]);
    }

    #[test]
    fn excerpts_stop_at_160_characters_on_a_character_boundary() {
        let text = "é".repeat(300);
        // A unit span that splits a character cannot start the excerpt.
        let units = [EvidenceUnit {
            id: "T01".into(),
            label: None,
            error: true,
            char_span: [1, 9],
        }];
        let top = top_evidence(vec![window(0, [0, text.len()], 1.0)], &text, &units).unwrap();
        assert_eq!(top[0].excerpt, "é".repeat(160));
        assert_eq!(top[0].turn_ids, ["T01"]);
    }
}
