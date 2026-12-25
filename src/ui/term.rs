//! Unified terminal output kit for lemmata commands.
//!
//! Every command follows one visual order: result headline first, one frameless
//! table (`<= 80` columns, dim header, left-aligned text, right-aligned numbers),
//! short notes, grouped warnings, and a `Next:` footer with exact commands.
//!
//! Only three symbols are used (`✓`, `✗`, `!`), with zero emoji. ANSI colour is
//! restricted to pass (green), fail (red), warning (amber/yellow), and dim
//! headers/secondary text. Both `NO_COLOR` (when non-empty) and non-TTY streams
//! disable all ANSI escape codes so piped and redirected output is 100 % plain
//! text. All caller-supplied text is sanitized through [`crate::ui::clean`] so
//! untrusted labels, file paths, or model IDs cannot inject terminal escapes.

use std::collections::HashMap;
use std::io::{self, IsTerminal, Write};

use crate::ui::clean;

/// Hard line-width budget for terminal tables, wrapped warnings, and errors.
pub const MAX_WIDTH: usize = 80;

/// Pass / good status symbol.
pub const PASS: &str = "✓";

/// Fail / bad status symbol.
pub const FAIL: &str = "✗";

/// Warning / caution status symbol.
pub const WARN: &str = "!";

/// Placeholder for an absent or non-finite metric value.
pub const DASH: &str = "-";

const ANSI_RESET: &str = "\x1b[0m";
const ANSI_DIM: &str = "\x1b[2m";
const ANSI_RED: &str = "\x1b[31m";
const ANSI_GREEN: &str = "\x1b[32m";
const ANSI_YELLOW: &str = "\x1b[33m";

const KIB: u64 = 1024;
const MIB: u64 = 1024 * KIB;
const GIB: u64 = 1024 * MIB;
const TIB: u64 = 1024 * GIB;

// ============================================================================
// Colour and TTY detection
// ============================================================================

/// Whether ANSI styling is emitted.
///
/// [`ColorMode::Auto`] enables styling only when the target stream is a TTY,
/// `NO_COLOR` is unset or empty, and `TERM` is not `"dumb"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorMode {
    /// Detect from TTY status, `NO_COLOR`, and `TERM`.
    #[default]
    Auto,
    /// Never emit ANSI escape codes (100 % plain text).
    Never,
    /// Always emit ANSI escape codes (deterministic for tests).
    Always,
}

impl ColorMode {
    /// Resolves colour policy for `stdout` right now.
    pub fn for_stdout() -> Self {
        Self::for_stream(&io::stdout())
    }

    /// Resolves colour policy for `stderr` right now.
    pub fn for_stderr() -> Self {
        Self::for_stream(&io::stderr())
    }

    /// Resolves colour policy for any stream implementing [`IsTerminal`].
    pub fn for_stream(stream: &impl IsTerminal) -> Self {
        if Self::Auto.resolve(stream.is_terminal(), Self::no_color_env(), is_dumb_term()) {
            Self::Always
        } else {
            Self::Never
        }
    }

    /// Returns `true` when `NO_COLOR` is set to a non-empty value (per no-color.org).
    pub fn no_color_env() -> bool {
        std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty())
    }

    /// Pure decision rule for whether colour is active.
    pub const fn resolve(self, is_tty: bool, no_color: bool, dumb_term: bool) -> bool {
        match self {
            Self::Always => true,
            Self::Never => false,
            Self::Auto => is_tty && !no_color && !dumb_term,
        }
    }

    /// Whether colour is enabled for `stdout`.
    pub fn enabled_for_stdout(self) -> bool {
        self.resolve(
            io::stdout().is_terminal(),
            Self::no_color_env(),
            is_dumb_term(),
        )
    }

    /// Whether colour is enabled for `stderr`.
    pub fn enabled_for_stderr(self) -> bool {
        self.resolve(
            io::stderr().is_terminal(),
            Self::no_color_env(),
            is_dumb_term(),
        )
    }
}

fn is_dumb_term() -> bool {
    std::env::var_os("TERM").is_some_and(|t| t == "dumb")
}

/// The three allowed terminal verdicts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Check passed, model promoted, or action succeeded (`✓`, green).
    Pass,
    /// Check failed, regression detected, or error (`✗`, red).
    Fail,
    /// Caution, partial result, or actionable hint (`!`, amber/yellow).
    Warn,
}

impl Verdict {
    /// Plain symbol for this verdict (`✓`, `✗`, or `!`).
    pub const fn symbol(self) -> &'static str {
        match self {
            Self::Pass => PASS,
            Self::Fail => FAIL,
            Self::Warn => WARN,
        }
    }

    /// Semantic colour role for this verdict.
    pub const fn tone(self) -> Tone {
        match self {
            Self::Pass => Tone::Pass,
            Self::Fail => Tone::Fail,
            Self::Warn => Tone::Warn,
        }
    }
}

/// The four permitted ANSI styling roles plus unstyled plain text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tone {
    /// Unstyled terminal text.
    #[default]
    Plain,
    /// Green pass/good highlight.
    Pass,
    /// Red fail/bad highlight.
    Fail,
    /// Amber/yellow warning highlight.
    Warn,
    /// Dim header or quiet secondary text.
    Dim,
}

impl Tone {
    const fn ansi_prefix(self) -> Option<&'static str> {
        match self {
            Self::Plain => None,
            Self::Pass => Some(ANSI_GREEN),
            Self::Fail => Some(ANSI_RED),
            Self::Warn => Some(ANSI_YELLOW),
            Self::Dim => Some(ANSI_DIM),
        }
    }
}

fn apply_tone(clean_text: &str, tone: Tone, styled: bool) -> String {
    if !styled || clean_text.is_empty() {
        return clean_text.to_string();
    }
    match tone.ansi_prefix() {
        Some(prefix) => format!("{prefix}{clean_text}{ANSI_RESET}"),
        None => clean_text.to_string(),
    }
}

/// Sanitizes `text` and applies `tone` when `color` resolves to styled output.
pub fn paint(text: &str, tone: Tone, color: ColorMode) -> String {
    let safe = sanitize(text);
    apply_tone(&safe, tone, color.enabled_for_stdout())
}

// ============================================================================
// Sanitization, ANSI stripping, Unicode display width, and truncation
// ============================================================================

/// Fast byte check for 7-bit ESC (`0x1b`) or UTF-8 lead byte `0xc2` (which
/// covers ECMA-48 8-bit C1 controls `U+0080..=U+009F`).
fn has_escape_introducer(s: &str) -> bool {
    s.bytes().any(|b| b == 0x1b || b == 0xc2)
}

/// Consumes an escape string payload until ST (`ESC \` or 8-bit `U+009C`),
/// plus BEL (`\x07`) when `allow_bel` is set (OSC).
fn consume_until_st(chars: &mut std::iter::Peekable<std::str::Chars<'_>>, allow_bel: bool) {
    while let Some(oc) = chars.next() {
        if (allow_bel && oc == '\x07') || oc == '\u{009c}' {
            break;
        }
        if oc == '\x1b' && chars.peek() == Some(&'\\') {
            chars.next();
            break;
        }
    }
}

/// Sanitizes untrusted text to one safe line with zero terminal escape codes,
/// control characters, or Unicode BiDi override characters.
///
/// Strips 7-bit and 8-bit OSC/DCS/APC/PM/SOS string sequences (including 8-bit
/// ST `\u{009c}` terminators) and 8-bit CSI sequences, then delegates 7-bit
/// CSI, 2-byte ESC, control characters, and BiDi overrides to
/// [`crate::ui::clean`].
pub fn sanitize(s: &str) -> String {
    if !has_escape_introducer(s) {
        return clean(s);
    }
    clean(&strip_escape_strings(s))
}

/// Removes 7-bit and 8-bit terminal escape string sequences (OSC/DCS/SOS/PM/APC)
/// and 8-bit CSI (`U+009B`) while leaving 7-bit CSI/2-byte ESC for
/// [`crate::ui::clean`].
fn strip_escape_strings(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\x1b' => match chars.peek().copied() {
                Some(']') => {
                    chars.next();
                    consume_until_st(&mut chars, true);
                    continue;
                }
                Some('P' | 'X' | '^' | '_') => {
                    chars.next();
                    consume_until_st(&mut chars, false);
                    continue;
                }
                _ => {}
            },
            // 8-bit C1 OSC
            '\u{009d}' => {
                consume_until_st(&mut chars, true);
                continue;
            }
            // 8-bit C1 DCS, SOS, PM, APC
            '\u{0090}' | '\u{0098}' | '\u{009e}' | '\u{009f}' => {
                consume_until_st(&mut chars, false);
                continue;
            }
            // 8-bit C1 CSI
            '\u{009b}' => {
                chars.by_ref().find(|ch| ('@'..='~').contains(ch));
                continue;
            }
            _ => {}
        }
        out.push(c);
    }
    out
}

/// Strips 7-bit and 8-bit ANSI CSI, OSC, DCS, SOS, PM, APC, and 2-byte ESC
/// sequences while preserving newlines and printable characters. Useful for
/// measuring or testing rendered output.
pub fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\x1b' => match chars.next() {
                Some('[') => {
                    chars.by_ref().find(|ch| ('@'..='~').contains(ch));
                }
                Some(']') => consume_until_st(&mut chars, true),
                Some('P' | 'X' | '^' | '_') => consume_until_st(&mut chars, false),
                Some(_) | None => {}
            },
            '\u{009b}' => {
                chars.by_ref().find(|ch| ('@'..='~').contains(ch));
            }
            '\u{009d}' => consume_until_st(&mut chars, true),
            '\u{0090}' | '\u{0098}' | '\u{009e}' | '\u{009f}' => {
                consume_until_st(&mut chars, false);
            }
            _ => out.push(c),
        }
    }
    out
}

/// Visible terminal column width of a single Unicode scalar value.
fn char_width(c: char) -> usize {
    if c.is_control() || is_zero_width(c) {
        0
    } else if is_wide_char(c) {
        2
    } else {
        1
    }
}

fn is_zero_width(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x0300..=0x036F   // Combining Diacritical Marks
        | 0x0483..=0x0489 // Cyrillic combining marks
        | 0x0591..=0x05BD // Hebrew combining marks
        | 0x05BF
        | 0x05C1..=0x05C2
        | 0x05C4..=0x05C5
        | 0x05C7
        | 0x0610..=0x061A // Arabic combining marks
        | 0x061C          // Arabic Letter Mark
        | 0x064B..=0x065F // Arabic harakat
        | 0x0670
        | 0x06D6..=0x06DC
        | 0x06DF..=0x06E4
        | 0x06E7..=0x06E8
        | 0x06EA..=0x06ED
        | 0x0711
        | 0x0730..=0x074A
        | 0x07A6..=0x07B0
        | 0x07EB..=0x07F3
        | 0x0816..=0x0819
        | 0x081B..=0x0823
        | 0x0825..=0x0827
        | 0x0829..=0x082D
        | 0x0859..=0x085B
        | 0x08D3..=0x08E1
        | 0x08E3..=0x0902
        | 0x093A
        | 0x093C
        | 0x0941..=0x0948
        | 0x094D
        | 0x0951..=0x0957
        | 0x0962..=0x0963
        | 0x115F..=0x1160 // Hangul fillers
        | 0x1AB0..=0x1AFF // Combining Diacritical Marks Extended
        | 0x1DC0..=0x1DFF // Combining Diacritical Marks Supplement
        | 0x200B..=0x200F // ZWSP, ZWNJ, ZWJ, LRM, RLM
        | 0x202A..=0x202E // BiDi embeddings/overrides
        | 0x2060..=0x206F // Word joiner, invisible ops, BiDi isolates
        | 0x20D0..=0x20FF // Combining marks for symbols
        | 0x3099..=0x309A // Combining Katakana-Hiragana voiced sound marks
        | 0xFE00..=0xFE0F // Variation Selectors
        | 0xFE20..=0xFE2F // Combining Half Marks
        | 0xFEFF          // BOM / ZWNBSP
        | 0xE0100..=0xE01EF // Variation Selectors Supplement
    )
}

fn is_wide_char(c: char) -> bool {
    let cp = c as u32;
    matches!(
        cp,
        0x1100..=0x115E   // Hangul Jamo
        | 0x231A..=0x231B
        | 0x2329..=0x232A
        | 0x23E9..=0x23EC
        | 0x23F0
        | 0x23F3
        | 0x25FD..=0x25FE
        | 0x2614..=0x2615
        | 0x2648..=0x2653
        | 0x267F
        | 0x2693
        | 0x26A1
        | 0x26AA..=0x26AB
        | 0x26BD..=0x26BE
        | 0x26C4..=0x26C5
        | 0x26CE
        | 0x26D4
        | 0x26EA
        | 0x26F2..=0x26F3
        | 0x26F5
        | 0x26FA
        | 0x26FD
        | 0x2705
        | 0x270A..=0x270B
        | 0x2728
        | 0x274C
        | 0x274E
        | 0x2753..=0x2755
        | 0x2757
        | 0x2795..=0x2797
        | 0x27B0
        | 0x27BF
        | 0x2B1B..=0x2B1C
        | 0x2B50
        | 0x2B55
        | 0x2E80..=0x303E // CJK radicals, Kangxi, symbols, punctuation
        | 0x3040..=0xA4CF // Hiragana, Katakana, Bopomofo, Hangul compat, CJK Unified
        | 0xA960..=0xA97F // Hangul Jamo Extended-A
        | 0xAC00..=0xD7A3 // Hangul Syllables
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0xFE10..=0xFE19 // Vertical forms
        | 0xFE30..=0xFE6F // CJK Compatibility Forms & Small Form Variants
        | 0xFF01..=0xFF60 // Fullwidth Forms
        | 0xFFE0..=0xFFE6 // Fullwidth Signs
        | 0x1F004
        | 0x1F0CF
        | 0x1F170..=0x1F251
        | 0x1F300..=0x1FAFF // Symbols, pictographs, emoji
        | 0x20000..=0x3FFFD // CJK Extensions B..I & Compatibility Supplement
    )
}

/// Visible display width of `s` in terminal columns, ignoring ANSI escape
/// sequences and accounting for zero-width combining marks and wide CJK /
/// fullwidth characters.
pub fn display_width(s: &str) -> usize {
    if !has_escape_introducer(s) {
        return s.chars().map(char_width).sum();
    }
    strip_ansi(s).chars().map(char_width).sum()
}

/// Truncates plain (ANSI-free) text to at most `limit` visible columns using
/// `…` when text overflows.
fn truncate_width(s: &str, limit: usize, mode: Truncate) -> String {
    if limit == 0 {
        return String::new();
    }
    let total = display_width(s);
    if total <= limit {
        return s.to_string();
    }
    if limit == 1 {
        return "…".to_string();
    }
    match mode {
        Truncate::End => {
            let budget = limit - 1;
            let mut out = String::new();
            let mut used = 0usize;
            for c in s.chars() {
                let w = char_width(c);
                if w == 0 {
                    // Only keep combining marks attached to an already-kept base char.
                    if !out.is_empty() {
                        out.push(c);
                    }
                    continue;
                }
                if used + w > budget {
                    break;
                }
                out.push(c);
                used += w;
            }
            out.push('…');
            out
        }
        Truncate::Middle => {
            let budget = limit - 1;
            let head_budget = budget.div_ceil(2);
            let tail_budget = budget - head_budget;

            let mut head = String::new();
            let mut head_used = 0usize;
            for c in s.chars() {
                let w = char_width(c);
                if w == 0 {
                    if !head.is_empty() {
                        head.push(c);
                    }
                    continue;
                }
                if head_used + w > head_budget {
                    break;
                }
                head.push(c);
                head_used += w;
            }

            // Collect suffix clusters from the right so combining marks stay attached
            // to their base character and never dangle after `…`.
            let chars: Vec<char> = s.chars().collect();
            let mut clusters: Vec<&[char]> = Vec::new();
            let mut i = 0;
            while i < chars.len() {
                let start = i;
                i += 1;
                while i < chars.len() && char_width(chars[i]) == 0 {
                    i += 1;
                }
                clusters.push(&chars[start..i]);
            }

            let mut tail_clusters: Vec<&[char]> = Vec::new();
            let mut tail_used = 0usize;
            for cluster in clusters.into_iter().rev() {
                let cw: usize = cluster.iter().copied().map(char_width).sum();
                if cw == 0 {
                    continue;
                }
                if tail_used + cw > tail_budget {
                    break;
                }
                tail_clusters.push(cluster);
                tail_used += cw;
            }
            tail_clusters.reverse();

            let mut out = head;
            out.push('…');
            for cluster in tail_clusters {
                for &c in cluster {
                    out.push(c);
                }
            }
            out
        }
    }
}

// ============================================================================
// Status and verdict lines
// ============================================================================

/// Formats a single result headline: `<symbol> <headline>`.
pub fn status_line(verdict: Verdict, headline: &str, color: ColorMode) -> String {
    status_line_styled(verdict, headline, color.enabled_for_stdout())
}

fn status_line_styled(verdict: Verdict, headline: &str, styled: bool) -> String {
    let sym = apply_tone(verdict.symbol(), verdict.tone(), styled);
    let safe = sanitize(headline);
    let trimmed = safe.trim();
    if trimmed.is_empty() {
        sym
    } else {
        format!("{sym} {trimmed}")
    }
}

/// Formats a verdict-tagged headline: `<symbol> <TAG>  <headline>`.
///
/// Example: `✓ PROMOTE  Use the new model: 79.4 % right vs 45.0 % base (+34.4 pts).`
pub fn verdict_line(verdict: Verdict, tag: &str, headline: &str, color: ColorMode) -> String {
    verdict_line_styled(verdict, tag, headline, color.enabled_for_stdout())
}

fn verdict_line_styled(verdict: Verdict, tag: &str, headline: &str, styled: bool) -> String {
    let safe_tag = sanitize(tag);
    let safe_head = sanitize(headline);
    let trimmed_tag = safe_tag.trim();
    let trimmed_head = safe_head.trim();
    if trimmed_tag.is_empty() {
        return status_line_styled(verdict, trimmed_head, styled);
    }
    let badge = apply_tone(
        &format!("{} {trimmed_tag}", verdict.symbol()),
        verdict.tone(),
        styled,
    );
    if trimmed_head.is_empty() {
        badge
    } else {
        format!("{badge}  {trimmed_head}")
    }
}

/// Formats a green pass line: `✓ <headline>`.
pub fn pass(headline: &str, color: ColorMode) -> String {
    status_line(Verdict::Pass, headline, color)
}

/// Formats a red fail line: `✗ <headline>`.
pub fn fail(headline: &str, color: ColorMode) -> String {
    status_line(Verdict::Fail, headline, color)
}

/// Formats an amber warning line: `! <headline>`.
pub fn warn(headline: &str, color: ColorMode) -> String {
    status_line(Verdict::Warn, headline, color)
}

// ============================================================================
// Shared number formatters (matching ui::html and design/SPEC.md)
// ============================================================================

fn norm_zero(v: f64, eps: f64) -> f64 {
    if v.abs() < eps { 0.0 } else { v }
}

/// Formats a fraction in `0.0..=1.0` as one-decimal percentage with a space before `%`.
///
/// Examples: `0.794` -> `"79.4 %"`, `1.0` -> `"100.0 %"`, `NaN` -> `"-"`.
pub fn fmt_pct(fraction: f64) -> String {
    let raw = fraction * 100.0;
    if !raw.is_finite() {
        return DASH.to_string();
    }
    let pct = norm_zero(raw, 0.05);
    format!("{pct:.1} %")
}

/// Formats an optional fraction via [`fmt_pct`], returning `"-"` for `None`.
pub fn fmt_pct_opt(fraction: Option<f64>) -> String {
    fraction.map_or_else(|| DASH.to_string(), fmt_pct)
}

/// Formats a confidence interval of fractions as `"72.2 to 85.8 %"`.
pub fn fmt_pct_interval(lo: f64, hi: f64) -> String {
    let lo_raw = lo * 100.0;
    let hi_raw = hi * 100.0;
    if !lo_raw.is_finite() || !hi_raw.is_finite() {
        return DASH.to_string();
    }
    let lo_pct = norm_zero(lo_raw, 0.05);
    let hi_pct = norm_zero(hi_raw, 0.05);
    format!("{lo_pct:.1} to {hi_pct:.1} %")
}

/// Formats a fraction difference as signed percentage points with unit `pts`.
///
/// Examples: `0.344` -> `"+34.4 pts"`, `-0.012` -> `"-1.2 pts"`, `NaN` -> `"-"`.
pub fn fmt_pts_delta(fraction_delta: f64) -> String {
    let raw = fraction_delta * 100.0;
    if !raw.is_finite() {
        return DASH.to_string();
    }
    let pts = norm_zero(raw, 0.05);
    format!("{pts:+.1} pts")
}

/// Formats a signed percentage-point interval from fraction bounds as `"+24.7 to +45.9 pts"`.
pub fn fmt_pts_interval(lo: f64, hi: f64) -> String {
    let lo_raw = lo * 100.0;
    let hi_raw = hi * 100.0;
    if !lo_raw.is_finite() || !hi_raw.is_finite() {
        return DASH.to_string();
    }
    let lo_pts = norm_zero(lo_raw, 0.05);
    let hi_pts = norm_zero(hi_raw, 0.05);
    format!("{lo_pts:+.1} to {hi_pts:+.1} pts")
}

/// Formats a loss, probability, F1, ECE, Brier, AURC, or MAE to three decimals.
///
/// Examples: `0.79` -> `"0.790"`, `0.039` -> `"0.039"`, `NaN` -> `"-"`.
pub fn fmt_score(v: f64) -> String {
    if !v.is_finite() {
        return DASH.to_string();
    }
    let v = norm_zero(v, 0.0005);
    format!("{v:.3}")
}

/// Formats an optional score via [`fmt_score`], returning `"-"` for `None`.
pub fn fmt_score_opt(v: Option<f64>) -> String {
    v.map_or_else(|| DASH.to_string(), fmt_score)
}

/// Formats a signed change in a 3-decimal score (e.g. `"+0.364"`, `"-0.979"`).
pub fn fmt_score_delta(delta: f64) -> String {
    if !delta.is_finite() {
        return DASH.to_string();
    }
    let d = norm_zero(delta, 0.0005);
    format!("{d:+.3}")
}

/// Formats a p-value: `"< 0.001"` below `0.001`, otherwise three decimals (`"0.184"`).
pub fn fmt_p_value(p: f64) -> String {
    if !p.is_finite() || p < 0.0 {
        return DASH.to_string();
    }
    let p = p.min(1.0);
    if p < 0.001 {
        "< 0.001".to_string()
    } else {
        format!("{p:.3}")
    }
}

/// Formats latency in milliseconds to one decimal with unit (`"28.1 ms"`).
pub fn fmt_ms(ms: f64) -> String {
    if !ms.is_finite() || ms < 0.0 {
        return DASH.to_string();
    }
    let ms = norm_zero(ms, 0.05);
    format!("{ms:.1} ms")
}

/// Formats a duration in seconds compactly (`"1.4 s"`, `"35 s"`, `"4m 12s"`, `"1h 05m"`).
pub fn fmt_secs(secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 || secs > 1e15 {
        return DASH.to_string();
    }
    if secs < 10.0 {
        let s = norm_zero(secs, 0.05);
        if (s - s.round()).abs() < 0.05 {
            format!("{:.0} s", s.round())
        } else {
            format!("{s:.1} s")
        }
    } else if secs < 59.5 {
        format!("{:.0} s", secs.round())
    } else {
        let total = secs.round() as u64;
        let h = total / 3600;
        let m = (total % 3600) / 60;
        let s = total % 60;
        if h > 0 {
            format!("{h}h {m:02}m")
        } else {
            format!("{m}m {s:02}s")
        }
    }
}

/// Formats a byte count using binary powers of 1024 with a space before the unit.
///
/// Examples: `643_825_664` -> `"614 MB"`, `1_610_612_736` -> `"1.5 GB"`.
pub fn fmt_bytes(bytes: u64) -> String {
    if bytes < KIB {
        return format!("{bytes} B");
    }
    let kib = bytes as f64 / KIB as f64;
    if bytes < MIB && kib < 1023.5 {
        return if kib < 9.95 {
            format!("{kib:.1} KB")
        } else {
            format!("{kib:.0} KB")
        };
    }
    let mib = bytes as f64 / MIB as f64;
    if bytes < GIB && mib < 1023.5 {
        return if mib < 9.95 {
            format!("{mib:.1} MB")
        } else {
            format!("{mib:.0} MB")
        };
    }
    let gib = bytes as f64 / GIB as f64;
    if bytes < TIB && gib < 1023.95 {
        return format!("{gib:.1} GB");
    }
    let tib = bytes as f64 / TIB as f64;
    format!("{tib:.1} TB")
}

/// Formats a US dollar amount (`"$0.00"`, `"$0.006"`, `"$0.01"`, `"$1.60"`, `"$1,250.00"`).
///
/// Sub-cent non-zero costs keep three decimals (`"$0.006"`) so small training
/// runs are never hidden as `"$0.00"`.
pub fn fmt_cost_usd(usd: f64) -> String {
    if !usd.is_finite() {
        return DASH.to_string();
    }
    let abs = usd.abs();
    if abs == 0.0 || (usd < 0.0 && abs < 0.0005) {
        return "$0.00".to_string();
    }
    if usd > 0.0 && abs < 0.0005 {
        return "< $0.001".to_string();
    }
    let sign = if usd < 0.0 { "-" } else { "" };
    if abs < 0.00995 {
        return format!("{sign}${abs:.3}");
    }
    if abs >= 1e15 {
        return format!("{sign}${abs:.2}");
    }
    let cents_rounded = (abs * 100.0).round() as u64;
    let whole = cents_rounded / 100;
    let frac = cents_rounded % 100;
    format!("{sign}${}.{frac:02}", fmt_count(whole))
}

/// Formats a per-1,000 serving cost: cents below `$0.01` (`"0.78 ¢"`), dollars at or above (`"$0.64"`).
pub fn fmt_cost_per_1k(usd: f64) -> String {
    if !usd.is_finite() || usd < 0.0 {
        return DASH.to_string();
    }
    if usd == 0.0 {
        return "$0.00".to_string();
    }
    if usd < 0.00005 {
        return "< 0.01 ¢".to_string();
    }
    if usd < 0.00995 {
        format!("{:.2} ¢", usd * 100.0)
    } else {
        fmt_cost_usd(usd)
    }
}

/// Formats an integer count with comma grouping above 999 (`"1,024"`, `"11,095"`).
pub fn fmt_count(n: u64) -> String {
    let digits = n.to_string();
    let len = digits.len();
    if len <= 3 {
        return digits;
    }
    let mut out = String::with_capacity(len + (len - 1) / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

// ============================================================================
// Frameless <= 80-column table
// ============================================================================

/// Horizontal alignment of a table column and its header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    /// Left-aligned text columns.
    Left,
    /// Right-aligned numeric columns.
    Right,
}

/// Where overflow text is cut when a column must shrink to fit `MAX_WIDTH`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Truncate {
    /// Cut the end (`long_name…`).
    #[default]
    End,
    /// Cut the middle (`hf:org/…-v2`), keeping distinguishing suffixes.
    Middle,
}

/// Column definition for [`Table`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Column {
    header: String,
    align: Align,
    truncate: Truncate,
}

impl Column {
    /// Creates a left-aligned text column.
    pub fn left(header: impl Into<String>) -> Self {
        Self {
            header: sanitize(&header.into()).trim().to_string(),
            align: Align::Left,
            truncate: Truncate::End,
        }
    }

    /// Creates a right-aligned numeric column.
    pub fn right(header: impl Into<String>) -> Self {
        Self {
            header: sanitize(&header.into()).trim().to_string(),
            align: Align::Right,
            truncate: Truncate::End,
        }
    }

    /// Truncates long cells in the middle rather than at the end.
    pub fn truncate_middle(mut self) -> Self {
        self.truncate = Truncate::Middle;
        self
    }
}

/// One cell in a [`Table`], carrying plain sanitized text and an optional
/// semantic [`Tone`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cell {
    text: String,
    tone: Tone,
}

impl Cell {
    /// Plain unstyled cell.
    pub fn text(s: impl Into<String>) -> Self {
        Self {
            text: sanitize(&s.into()).trim_end().to_string(),
            tone: Tone::Plain,
        }
    }

    /// Green pass cell.
    pub fn pass(s: impl Into<String>) -> Self {
        Self {
            text: sanitize(&s.into()).trim_end().to_string(),
            tone: Tone::Pass,
        }
    }

    /// Red fail cell.
    pub fn fail(s: impl Into<String>) -> Self {
        Self {
            text: sanitize(&s.into()).trim_end().to_string(),
            tone: Tone::Fail,
        }
    }

    /// Amber warning cell.
    pub fn warn(s: impl Into<String>) -> Self {
        Self {
            text: sanitize(&s.into()).trim_end().to_string(),
            tone: Tone::Warn,
        }
    }

    /// Dim secondary cell.
    pub fn dim(s: impl Into<String>) -> Self {
        Self {
            text: sanitize(&s.into()).trim_end().to_string(),
            tone: Tone::Dim,
        }
    }

    /// Status cell combining a verdict symbol and word (e.g. `✓ fixed`, `! kept`).
    pub fn status(verdict: Verdict, label: impl Into<String>) -> Self {
        let safe = sanitize(&label.into());
        let trimmed = safe.trim();
        let text = if trimmed.is_empty() {
            verdict.symbol().to_string()
        } else {
            format!("{} {trimmed}", verdict.symbol())
        };
        Self {
            text,
            tone: verdict.tone(),
        }
    }
}

impl From<String> for Cell {
    fn from(s: String) -> Self {
        Self::text(s)
    }
}

impl From<&str> for Cell {
    fn from(s: &str) -> Self {
        Self::text(s)
    }
}

impl From<&String> for Cell {
    fn from(s: &String) -> Self {
        Self::text(s.as_str())
    }
}

/// One frameless terminal table guaranteed to fit within `max_width` (default
/// [`MAX_WIDTH`] = 80) visible columns.
///
/// - Zero borders, box-drawing characters, or pipes.
/// - Column headers are dimmed (`\x1b[2m`) when colour is enabled and never
///   coloured with hues.
/// - Text columns shrink smoothly with `…` before numeric columns are touched.
#[derive(Debug, Clone)]
pub struct Table {
    columns: Vec<Column>,
    rows: Vec<Vec<Cell>>,
    max_width: usize,
    indent: usize,
}

impl Table {
    /// Creates a new frameless table with the given column specifications.
    pub fn new(columns: impl IntoIterator<Item = Column>) -> Self {
        Self {
            columns: columns.into_iter().collect(),
            rows: Vec::new(),
            max_width: MAX_WIDTH,
            indent: 2,
        }
    }

    /// Overrides the maximum visible line width (defaults to [`MAX_WIDTH`]).
    pub fn max_width(mut self, width: usize) -> Self {
        self.max_width = width;
        self
    }

    /// Overrides the left indent in spaces (defaults to `2`).
    pub fn indent(mut self, spaces: usize) -> Self {
        self.indent = spaces;
        self
    }

    /// Appends a row in place. Missing cells default to empty; extra cells are ignored.
    pub fn row<I, C>(&mut self, cells: I) -> &mut Self
    where
        I: IntoIterator<Item = C>,
        C: Into<Cell>,
    {
        let mut row: Vec<Cell> = cells
            .into_iter()
            .take(self.columns.len())
            .map(Into::into)
            .collect();
        while row.len() < self.columns.len() {
            row.push(Cell::text(""));
        }
        self.rows.push(row);
        self
    }

    /// Builder-style variant of [`Table::row`].
    pub fn with_row<I, C>(mut self, cells: I) -> Self
    where
        I: IntoIterator<Item = C>,
        C: Into<Cell>,
    {
        self.row(cells);
        self
    }

    /// Returns `true` when no data rows have been added.
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Number of data rows.
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Renders the table using `color` (resolving [`ColorMode::Auto`] against `stdout`).
    pub fn render(&self, color: ColorMode) -> String {
        self.render_styled(color.enabled_for_stdout())
    }

    fn render_styled(&self, styled: bool) -> String {
        if self.columns.is_empty() || self.max_width == 0 {
            return String::new();
        }
        let layout = self.compute_layout();
        if layout.widths.is_empty() {
            return String::new();
        }
        let indent_str = " ".repeat(layout.indent);
        let gutter_str = " ".repeat(layout.gutter);
        let kept = layout.widths.len();

        let mut lines = Vec::with_capacity(self.rows.len() + 1);

        // Header line (dim only, never hue-coloured).
        let mut head_line = String::new();
        for (i, &w) in layout.widths.iter().enumerate() {
            if i > 0 {
                head_line.push_str(&gutter_str);
            }
            let col = &self.columns[i];
            let text = truncate_width(&col.header, w, Truncate::End);
            let pad = w.saturating_sub(display_width(&text));
            let is_last = i + 1 == kept;
            match col.align {
                Align::Left => {
                    head_line.push_str(&text);
                    if !is_last {
                        for _ in 0..pad {
                            head_line.push(' ');
                        }
                    }
                }
                Align::Right => {
                    for _ in 0..pad {
                        head_line.push(' ');
                    }
                    head_line.push_str(&text);
                }
            }
        }
        let head_trimmed = head_line.trim_end();
        if head_trimmed.is_empty() {
            lines.push(String::new());
        } else {
            lines.push(format!(
                "{indent_str}{}",
                apply_tone(head_trimmed, Tone::Dim, styled)
            ));
        }

        // Data rows.
        let row_cap = layout
            .indent
            .saturating_add(layout.widths.iter().copied().sum::<usize>())
            .saturating_add(layout.gutter.saturating_mul(kept.saturating_sub(1)))
            .min(512)
            .saturating_add(16);
        for row in &self.rows {
            let mut body = String::with_capacity(row_cap);
            body.push_str(&indent_str);
            // Track trailing plain spaces so left-aligned final columns never leave trailing whitespace.
            let mut last_non_space_len = 0usize;
            for (i, &w) in layout.widths.iter().enumerate() {
                if i > 0 {
                    body.push_str(&gutter_str);
                }
                let col = &self.columns[i];
                let cell = &row[i];
                let text = truncate_width(&cell.text, w, col.truncate);
                let pad = w.saturating_sub(display_width(&text));
                let rendered = apply_tone(&text, cell.tone, styled);
                let is_last = i + 1 == kept;
                match col.align {
                    Align::Left => {
                        body.push_str(&rendered);
                        if !text.is_empty() {
                            last_non_space_len = body.len();
                        }
                        if !is_last {
                            for _ in 0..pad {
                                body.push(' ');
                            }
                        }
                    }
                    Align::Right => {
                        for _ in 0..pad {
                            body.push(' ');
                        }
                        body.push_str(&rendered);
                        if !text.is_empty() {
                            last_non_space_len = body.len();
                        }
                    }
                }
            }
            body.truncate(last_non_space_len);
            lines.push(body);
        }

        lines.join("\n")
    }

    fn compute_layout(&self) -> TableLayout {
        let ncols = self.columns.len();
        let natural: Vec<usize> = (0..ncols)
            .map(|i| {
                let head_w = display_width(&self.columns[i].header);
                let row_w = self
                    .rows
                    .iter()
                    .map(|r| display_width(&r[i].text))
                    .max()
                    .unwrap_or(0);
                head_w.max(row_w)
            })
            .collect();

        let indent = if self.max_width > self.indent.saturating_add(2) {
            self.indent
        } else {
            0
        };
        let avail = self.max_width.saturating_sub(indent);

        if ncols == 1 {
            return TableLayout {
                indent,
                gutter: 0,
                widths: vec![natural[0].min(avail)],
            };
        }

        let nat_sum: usize = natural.iter().sum();
        // Prefer comfortable 3-space gutters when natural widths fit easily,
        // tightening to 2-space gutters before shrinking any column.
        if nat_sum.saturating_add(3usize.saturating_mul(ncols - 1)) <= avail {
            return TableLayout {
                indent,
                gutter: 3,
                widths: natural,
            };
        }
        if nat_sum.saturating_add(2usize.saturating_mul(ncols - 1)) <= avail {
            return TableLayout {
                indent,
                gutter: 2,
                widths: natural,
            };
        }

        // Fit with 2-space gutters if text columns alone can absorb the excess
        // without crushing numeric columns below their natural width.
        if let Some(widths) = self.fit_with_gutter(&natural, avail, 2, false) {
            return TableLayout {
                indent,
                gutter: 2,
                widths,
            };
        }

        // Before shrinking numeric columns, tighten gutters to 1 space.
        if let Some(widths) = self.fit_with_gutter(&natural, avail, 1, false) {
            return TableLayout {
                indent,
                gutter: 1,
                widths,
            };
        }

        // Still over budget: shrink all columns with 1-space gutters.
        if let Some(widths) = self.fit_with_gutter(&natural, avail, 1, true) {
            return TableLayout {
                indent,
                gutter: 1,
                widths,
            };
        }

        // Extreme column count (e.g. > 40 columns in 80 chars): keep as many
        // leading columns as fit with 1-space gutters and >= 1 col each.
        let max_cols = avail.div_ceil(2).max(1).min(ncols);
        let kept_nat = &natural[..max_cols];
        let gutter = if max_cols > 1 { 1 } else { 0 };
        let widths = self
            .fit_with_gutter(kept_nat, avail, gutter, true)
            .unwrap_or_else(|| vec![1; max_cols]);
        TableLayout {
            indent,
            gutter,
            widths,
        }
    }

    fn fit_with_gutter(
        &self,
        natural: &[usize],
        avail: usize,
        gutter: usize,
        allow_shrink_numbers: bool,
    ) -> Option<Vec<usize>> {
        let k = natural.len();
        let gutter_total = gutter.saturating_mul(k.saturating_sub(1));
        if gutter_total >= avail {
            return None;
        }
        let budget = avail - gutter_total;
        let min_total: usize = natural.iter().map(|&w| w.min(1)).sum();
        if min_total > budget {
            return None;
        }

        let mut widths = natural.to_vec();

        // Pass 1: water-fill widest Left-aligned text columns down to soft floor 6.
        shrink_waterfill(&mut widths, budget, |i, w| {
            self.columns[i].align == Align::Left && w > natural[i].min(6)
        });
        if widths.iter().sum::<usize>() <= budget {
            return Some(widths);
        }

        // Pass 2: water-fill widest Left-aligned text columns down to hard floor 3.
        shrink_waterfill(&mut widths, budget, |i, w| {
            self.columns[i].align == Align::Left && w > natural[i].min(3)
        });
        if widths.iter().sum::<usize>() <= budget {
            return Some(widths);
        }

        if !allow_shrink_numbers {
            return None;
        }

        // Pass 3: shrink all columns down to 1 column if forced by tight width.
        shrink_waterfill(&mut widths, budget, |i, w| w > natural[i].min(1));
        (widths.iter().sum::<usize>() <= budget).then_some(widths)
    }
}

struct TableLayout {
    indent: usize,
    gutter: usize,
    widths: Vec<usize>,
}

/// Repeatedly trims 1 column from the widest eligible column until total width
/// fits `budget` or no column remains eligible.
fn shrink_waterfill<F>(widths: &mut [usize], budget: usize, eligible: F)
where
    F: Fn(usize, usize) -> bool,
{
    let mut sum: usize = widths.iter().sum();
    while sum > budget {
        let best = widths
            .iter()
            .enumerate()
            .filter(|&(i, &w)| eligible(i, w))
            .max_by_key(|&(_, &w)| w)
            .map(|(i, _)| i);
        let Some(idx) = best else {
            break;
        };
        widths[idx] -= 1;
        sum -= 1;
    }
}

// ============================================================================
// Grouped warnings
// ============================================================================

#[derive(Debug, Clone)]
struct WarningGroup {
    key: String,
    summary_template: Option<String>,
    details: Vec<String>,
}

/// Collects warnings and collapses identical or same-template entries into one
/// `! <message>` line with a count unless `verbose` is enabled.
#[derive(Debug, Clone, Default)]
pub struct WarningBag {
    groups: Vec<WarningGroup>,
    index: HashMap<String, usize>,
}

impl WarningBag {
    /// Creates an empty warning bag.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a plain warning; exact duplicates collapse automatically.
    pub fn push(&mut self, message: impl Into<String>) {
        let clean_msg = sanitize(&message.into());
        let trimmed = clean_msg.trim();
        if trimmed.is_empty() {
            return;
        }
        let key = format!("exact:{trimmed}");
        if let Some(&idx) = self.index.get(&key) {
            self.groups[idx].details.push(trimmed.to_string());
        } else {
            let idx = self.groups.len();
            self.index.insert(key.clone(), idx);
            self.groups.push(WarningGroup {
                key,
                summary_template: None,
                details: vec![trimmed.to_string()],
            });
        }
    }

    /// Adds a warning under a shared `group_key`.
    ///
    /// When more than one entry shares `group_key` and `verbose` is `false`,
    /// `summary_template` is rendered once with `{n}` replaced by the count.
    /// When only one entry is recorded or `verbose` is `true`, each individual
    /// `detail` is rendered.
    pub fn push_group(
        &mut self,
        group_key: impl Into<String>,
        summary_template: impl Into<String>,
        detail: impl Into<String>,
    ) {
        let clean_key = sanitize(&group_key.into());
        let clean_tpl = sanitize(&summary_template.into());
        let clean_detail = sanitize(&detail.into());
        let trimmed_detail = clean_detail.trim();
        if trimmed_detail.is_empty() {
            return;
        }
        let key = format!("group:{}", clean_key.trim());
        if let Some(&idx) = self.index.get(&key) {
            self.groups[idx].details.push(trimmed_detail.to_string());
        } else {
            let idx = self.groups.len();
            self.index.insert(key.clone(), idx);
            self.groups.push(WarningGroup {
                key,
                summary_template: Some(clean_tpl.trim().to_string()),
                details: vec![trimmed_detail.to_string()],
            });
        }
    }

    /// Adds an iterator of plain warnings.
    pub fn extend<I, S>(&mut self, iter: I)
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for item in iter {
            self.push(item);
        }
    }

    /// Returns `true` if no warnings were added.
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    /// Total number of individual warnings collected (before grouping).
    pub fn len(&self) -> usize {
        self.groups.iter().map(|g| g.details.len()).sum()
    }

    /// Number of collapsed warning groups.
    pub fn group_count(&self) -> usize {
        self.groups.len()
    }

    /// Renders all warnings wrapped to [`MAX_WIDTH`].
    pub fn render(&self, verbose: bool, color: ColorMode) -> String {
        self.render_width_styled(verbose, color.enabled_for_stderr(), MAX_WIDTH)
    }

    /// Renders all warnings wrapped to `max_width`.
    pub fn render_width(&self, verbose: bool, color: ColorMode, max_width: usize) -> String {
        self.render_width_styled(verbose, color.enabled_for_stderr(), max_width)
    }

    fn render_width_styled(&self, verbose: bool, styled: bool, max_width: usize) -> String {
        if self.groups.is_empty() {
            return String::new();
        }
        let mut rendered = Vec::new();
        for group in &self.groups {
            if verbose || group.details.len() == 1 {
                for detail in &group.details {
                    rendered.push(format_warning_item(detail, styled, max_width));
                }
            } else {
                let count_str = fmt_count(group.details.len() as u64);
                let summary = match &group.summary_template {
                    Some(tpl) if !tpl.is_empty() => {
                        if tpl.contains("{n}") {
                            let expanded = tpl.replace("{n}", &count_str);
                            if expanded.contains("--json") || expanded.contains("--verbose") {
                                expanded
                            } else {
                                format!("{expanded} Pass --json to see each.")
                            }
                        } else {
                            format!("{tpl} ({count_str} occurrences; pass --json to list each)")
                        }
                    }
                    _ => format!(
                        "{} ({count_str} occurrences; pass --json to list each)",
                        group.details[0]
                    ),
                };
                rendered.push(format_warning_item(&summary, styled, max_width));
            }
        }
        rendered.join("\n")
    }
}

fn format_warning_item(clean_text: &str, styled: bool, max_width: usize) -> String {
    let bang = apply_tone(WARN, Tone::Warn, styled);
    wrap_hanging(&format!("{bang} "), 2, "  ", 2, clean_text, max_width)
}

/// Renders a slice of plain warning messages, collapsing equal messages unless
/// `verbose` is `true`.
pub fn render_warnings<S: AsRef<str>>(warnings: &[S], verbose: bool, color: ColorMode) -> String {
    let mut bag = WarningBag::new();
    for w in warnings {
        bag.push(w.as_ref());
    }
    bag.render(verbose, color)
}

// ============================================================================
// Actionable errors
// ============================================================================

/// Formats an actionable error matching `design/cli/error.txt`:
///
/// ```text
/// ✗ <what is wrong>
///
///   Why: <why>
///
/// Next:
///   <fix command>
/// ```
///
/// All text is sanitized and cleanly wrapped to [`MAX_WIDTH`] (80 columns).
pub fn format_error<S: AsRef<str>>(
    what: &str,
    why: &str,
    fix_cmds: &[S],
    color: ColorMode,
) -> String {
    format_error_styled(what, why, fix_cmds, color.enabled_for_stderr(), MAX_WIDTH)
}

fn format_error_styled<S: AsRef<str>>(
    what: &str,
    why: &str,
    fix_cmds: &[S],
    styled: bool,
    max_width: usize,
) -> String {
    let safe_what = sanitize(what);
    let safe_why = sanitize(why);
    let cross = apply_tone(FAIL, Tone::Fail, styled);

    let mut sections = Vec::new();
    let head = if safe_what.trim().is_empty() {
        cross
    } else {
        wrap_hanging(
            &format!("{cross} "),
            2,
            "  ",
            2,
            safe_what.trim(),
            max_width,
        )
    };
    sections.push(head);

    if !safe_why.trim().is_empty() {
        sections.push(wrap_hanging(
            "  Why: ",
            7,
            "  ",
            2,
            safe_why.trim(),
            max_width,
        ));
    }

    let next = render_next_styled(fix_cmds, styled, max_width);
    if !next.is_empty() {
        sections.push(next);
    }

    sections.join("\n\n")
}

// ============================================================================
// Next: footer
// ============================================================================

/// Renders a `Next:` block with one or more exact commands, wrapping long
/// commands cleanly with ` \` continuations at shell-token boundaries.
pub fn render_next<S: AsRef<str>>(commands: &[S], color: ColorMode) -> String {
    render_next_width(commands, color, MAX_WIDTH)
}

/// Renders a `Next:` block wrapped to `max_width`.
pub fn render_next_width<S: AsRef<str>>(
    commands: &[S],
    color: ColorMode,
    max_width: usize,
) -> String {
    render_next_styled(commands, color.enabled_for_stdout(), max_width)
}

fn render_next_styled<S: AsRef<str>>(commands: &[S], styled: bool, max_width: usize) -> String {
    let cleaned: Vec<String> = commands
        .iter()
        .map(|c| sanitize(c.as_ref()).trim().to_string())
        .filter(|c| !c.is_empty())
        .collect();
    if cleaned.is_empty() {
        return String::new();
    }
    let mut lines = Vec::with_capacity(cleaned.len() + 1);
    lines.push(apply_tone("Next:", Tone::Dim, styled));
    for cmd in &cleaned {
        lines.extend(wrap_shell_command(cmd, max_width));
    }
    lines.join("\n")
}

/// Splits a shell command into tokens while keeping quoted arguments together.
fn split_shell_tokens(cmd: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;

    for c in cmd.chars() {
        if escaped {
            cur.push(c);
            escaped = false;
            continue;
        }
        match (quote, c) {
            (None, '\\') => {
                cur.push(c);
                escaped = true;
            }
            (None, '\'' | '"') => {
                quote = Some(c);
                cur.push(c);
            }
            (Some(q), ch) if q == ch => {
                quote = None;
                cur.push(ch);
            }
            (Some('"'), '\\') => {
                cur.push(c);
                escaped = true;
            }
            (None, ch) if ch.is_whitespace() => {
                if !cur.is_empty() {
                    tokens.push(std::mem::take(&mut cur));
                }
            }
            (_, ch) => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

/// Groups `--flag value` / `-c value` pairs when the pair fits within
/// `max_width` on a continuation line, so line wrapping keeps short option
/// pairs together without overflowing on long paths or quoted positional args.
fn group_shell_units(tokens: Vec<String>, max_width: usize) -> Vec<String> {
    let mut units = Vec::with_capacity(tokens.len());
    let len = tokens.len();
    let mut i = 0;
    while i < len {
        let tok = &tokens[i];
        let is_opt = tok.starts_with('-') && tok != "-" && tok != "--" && !tok.contains('=');
        if is_opt && i + 1 < len && !tokens[i + 1].starts_with('-') {
            let next = &tokens[i + 1];
            let suffix_reserve = if i + 2 == len { 0 } else { 2 };
            let glued_w = 4usize
                .saturating_add(display_width(tok))
                .saturating_add(1)
                .saturating_add(display_width(next))
                .saturating_add(suffix_reserve);
            if glued_w <= max_width {
                units.push(format!("{tok} {next}"));
                i += 2;
                continue;
            }
        }
        units.push(tok.clone());
        i += 1;
    }
    units
}

/// Wraps a shell command with 2-space initial indent, 4-space continuation
/// indent, and ` \` line continuations so normal commands stay `<= max_width`
/// without corrupting individual file paths, short `--flag value` pairs, or
/// quoted arguments.
fn wrap_shell_command(cmd: &str, max_width: usize) -> Vec<String> {
    let units = group_shell_units(split_shell_tokens(cmd), max_width);
    if units.is_empty() {
        return Vec::new();
    }
    let joined = units.join(" ");
    if 2usize.saturating_add(display_width(&joined)) <= max_width {
        return vec![format!("  {joined}")];
    }

    let mut lines = Vec::new();
    let mut cur = String::from("  ");
    let mut cur_w = 2usize;
    let mut has_unit = false;

    for (idx, unit) in units.iter().enumerate() {
        let unit_w = display_width(unit);
        let is_last = idx + 1 == units.len();
        // Reserve 2 columns for trailing " \" if more units follow.
        let suffix_reserve = if is_last { 0 } else { 2 };
        let needed = if has_unit {
            1usize.saturating_add(unit_w)
        } else {
            unit_w
        };

        if has_unit && cur_w.saturating_add(needed).saturating_add(suffix_reserve) > max_width {
            cur.push_str(" \\");
            lines.push(cur);
            cur = format!("    {unit}");
            cur_w = 4usize.saturating_add(unit_w);
            has_unit = true;
        } else {
            if has_unit {
                cur.push(' ');
                cur_w = cur_w.saturating_add(1);
            }
            cur.push_str(unit);
            cur_w = cur_w.saturating_add(unit_w);
            has_unit = true;
        }
    }
    if has_unit {
        lines.push(cur);
    }
    lines
}

// ============================================================================
// Wrapping helper for prose (warnings, notes, errors)
// ============================================================================

fn wrap_hanging(
    first_prefix: &str,
    first_prefix_w: usize,
    cont_prefix: &str,
    cont_prefix_w: usize,
    clean_text: &str,
    max_width: usize,
) -> String {
    let words: Vec<&str> = clean_text.split_whitespace().collect();
    if words.is_empty() {
        return first_prefix.trim_end().to_string();
    }
    let limit = max_width.max(first_prefix_w.max(cont_prefix_w).saturating_add(1));
    let mut lines: Vec<String> = Vec::new();
    let mut cur = String::from(first_prefix);
    let mut cur_w = first_prefix_w;
    let mut line_has_word = false;

    for word in words {
        let word_w = display_width(word);
        let avail_now = limit.saturating_sub(cur_w);
        let needed = if line_has_word { 1 + word_w } else { word_w };

        if needed <= avail_now {
            if line_has_word {
                cur.push(' ');
                cur_w += 1;
            }
            cur.push_str(word);
            cur_w += word_w;
            line_has_word = true;
            continue;
        }

        if line_has_word {
            lines.push(cur);
            cur = String::from(cont_prefix);
            cur_w = cont_prefix_w;
            line_has_word = false;
        } else if first_prefix_w > cont_prefix_w && word_w <= limit.saturating_sub(cont_prefix_w) {
            lines.push(cur.trim_end().to_string());
            cur = String::from(cont_prefix);
            cur_w = cont_prefix_w;
        }

        let cont_avail = limit.saturating_sub(cur_w);
        if word_w <= cont_avail {
            cur.push_str(word);
            cur_w += word_w;
            line_has_word = true;
        } else {
            // Unbreakable long word: split cleanly by display width so every line stays <= max_width.
            let mut rest = word;
            while !rest.is_empty() {
                let avail = limit.saturating_sub(cur_w).max(1);
                let (chunk, next_rest) = split_prefix_by_width(rest, avail);
                cur.push_str(chunk);
                cur_w += display_width(chunk);
                line_has_word = true;
                rest = next_rest;
                if !rest.is_empty() {
                    lines.push(cur);
                    cur = String::from(cont_prefix);
                    cur_w = cont_prefix_w;
                    line_has_word = false;
                }
            }
        }
    }

    if line_has_word {
        lines.push(cur);
    }
    lines.join("\n")
}

/// Splits `s` into `(head, tail)` where `display_width(head) <= max_w`
/// (taking at least one cluster so the caller always makes forward progress).
fn split_prefix_by_width(s: &str, max_w: usize) -> (&str, &str) {
    let mut width = 0usize;
    let mut cut = 0usize;
    let mut iter = s.char_indices().peekable();
    while let Some((idx, ch)) = iter.next() {
        let w = char_width(ch);
        if cut > 0 && w > 0 && width + w > max_w {
            return (&s[..cut], &s[cut..]);
        }
        width += w;
        cut = idx + ch.len_utf8();
        // Attach following combining marks to the current base char.
        while let Some(&(next_idx, next_ch)) = iter.peek() {
            if char_width(next_ch) == 0 {
                iter.next();
                cut = next_idx + next_ch.len_utf8();
            } else {
                break;
            }
        }
        if width >= max_w {
            break;
        }
    }
    (&s[..cut], &s[cut..])
}

// ============================================================================
// Result-first composable Report builder and stream helpers
// ============================================================================

/// Result-first command output builder enforcing the uniform terminal layout:
///
/// 1. Verdict or status headline
/// 2. Frameless table(s) (`<= 80` columns)
/// 3. Concise notes (2-space indented, wrapped `<= 80` columns)
/// 4. Grouped warnings (full detail available via `--json`)
/// 5. `Next:` footer with exact commands
///
/// Use [`Report::print`] or [`Report::write_split`] to keep results on `stdout`
/// and warnings on `stderr`.
#[derive(Debug, Clone)]
pub struct Report {
    verdict: Verdict,
    tag: Option<String>,
    headline: String,
    tables: Vec<Table>,
    notes: Vec<String>,
    warnings: WarningBag,
    verbose: bool,
    next_cmds: Vec<String>,
    max_width: usize,
}

impl Report {
    /// Starts a report with a status headline (`<symbol> <headline>`).
    pub fn status(verdict: Verdict, headline: impl Into<String>) -> Self {
        Self {
            verdict,
            tag: None,
            headline: headline.into(),
            tables: Vec::new(),
            notes: Vec::new(),
            warnings: WarningBag::new(),
            verbose: false,
            next_cmds: Vec::new(),
            max_width: MAX_WIDTH,
        }
    }

    /// Starts a report with a tagged verdict headline (`<symbol> <TAG>  <headline>`).
    pub fn verdict(verdict: Verdict, tag: impl Into<String>, headline: impl Into<String>) -> Self {
        Self {
            verdict,
            tag: Some(tag.into()),
            headline: headline.into(),
            tables: Vec::new(),
            notes: Vec::new(),
            warnings: WarningBag::new(),
            verbose: false,
            next_cmds: Vec::new(),
            max_width: MAX_WIDTH,
        }
    }

    /// Adds a frameless table.
    pub fn table(mut self, table: Table) -> Self {
        self.tables.push(table);
        self
    }

    /// Appends one indented note line below the table.
    pub fn note(mut self, line: impl Into<String>) -> Self {
        let safe = sanitize(&line.into());
        if !safe.trim().is_empty() {
            self.notes.push(safe.trim().to_string());
        }
        self
    }

    /// Appends multiple indented note lines below the table.
    pub fn notes<I, S>(mut self, lines: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        for line in lines {
            self = self.note(line);
        }
        self
    }

    /// Adds a plain warning (auto-grouped on exact duplicates).
    pub fn warning(mut self, message: impl Into<String>) -> Self {
        self.warnings.push(message);
        self
    }

    /// Adds a grouped template warning (see [`WarningBag::push_group`]).
    pub fn warning_group(
        mut self,
        group_key: impl Into<String>,
        summary_template: impl Into<String>,
        detail: impl Into<String>,
    ) -> Self {
        self.warnings
            .push_group(group_key, summary_template, detail);
        self
    }

    /// Replaces or merges warnings from an existing [`WarningBag`].
    pub fn warnings(mut self, bag: WarningBag) -> Self {
        for group in bag.groups {
            match group.summary_template {
                Some(tpl) => {
                    let raw_key = group.key.strip_prefix("group:").unwrap_or(&group.key);
                    for detail in group.details {
                        self.warnings.push_group(raw_key, &tpl, detail);
                    }
                }
                None => {
                    for detail in group.details {
                        self.warnings.push(detail);
                    }
                }
            }
        }
        self
    }

    /// Controls whether grouped warnings expand into every individual item.
    pub fn verbose(mut self, verbose: bool) -> Self {
        self.verbose = verbose;
        self
    }

    /// Adds an exact command to the `Next:` footer.
    pub fn next_cmd(mut self, cmd: impl Into<String>) -> Self {
        self.next_cmds.push(cmd.into());
        self
    }

    /// Adds multiple exact commands to the `Next:` footer.
    pub fn next_cmds<I, S>(mut self, cmds: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.next_cmds.extend(cmds.into_iter().map(Into::into));
        self
    }

    /// Overrides the maximum width (defaults to [`MAX_WIDTH`]).
    pub fn max_width(mut self, width: usize) -> Self {
        self.max_width = width;
        self
    }

    fn render_headline_styled(&self, styled: bool) -> String {
        let safe_head = sanitize(&self.headline);
        let trimmed_head = safe_head.trim();
        let max_w = self.max_width;
        let sym = self.verdict.symbol();
        let tone = self.verdict.tone();

        if let Some(tag) = &self.tag {
            let safe_tag = sanitize(tag);
            let trimmed_tag = safe_tag.trim();
            if !trimmed_tag.is_empty() {
                let badge_plain = format!("{sym} {trimmed_tag}");
                let badge_w = display_width(&badge_plain);
                let badge = if badge_w <= max_w || max_w == 0 {
                    apply_tone(&badge_plain, tone, styled)
                } else {
                    wrap_hanging("", 0, "  ", 2, &badge_plain, max_w)
                        .lines()
                        .map(|l| apply_tone(l, tone, styled))
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                if trimmed_head.is_empty() {
                    return badge;
                }
                if badge_w
                    .saturating_add(2)
                    .saturating_add(display_width(trimmed_head))
                    <= max_w
                {
                    return format!("{badge}  {trimmed_head}");
                }
                if badge_w.saturating_add(2) < max_w {
                    return wrap_hanging(
                        &format!("{badge}  "),
                        badge_w + 2,
                        "  ",
                        2,
                        trimmed_head,
                        max_w,
                    );
                }
                let head_lines = wrap_hanging("  ", 2, "  ", 2, trimmed_head, max_w);
                return format!("{badge}\n{head_lines}");
            }
        }

        let styled_sym = apply_tone(sym, tone, styled);
        if trimmed_head.is_empty() {
            return styled_sym;
        }
        if 2usize.saturating_add(display_width(trimmed_head)) <= max_w {
            format!("{styled_sym} {trimmed_head}")
        } else {
            wrap_hanging(&format!("{styled_sym} "), 2, "  ", 2, trimmed_head, max_w)
        }
    }

    fn render_body_styled(&self, styled: bool) -> String {
        let mut sections = vec![self.render_headline_styled(styled)];

        for table in &self.tables {
            let mut t = table.clone();
            if t.max_width > self.max_width {
                t.max_width = self.max_width;
            }
            let rendered = t.render_styled(styled);
            if !rendered.is_empty() {
                sections.push(rendered);
            }
        }

        if !self.notes.is_empty() {
            let wrapped: Vec<String> = self
                .notes
                .iter()
                .map(|n| wrap_hanging("  ", 2, "  ", 2, n, self.max_width))
                .collect();
            sections.push(wrapped.join("\n"));
        }

        sections.join("\n\n")
    }

    /// Renders the complete report (headline, tables, notes, warnings, `Next:`)
    /// into one string ending with `\n`.
    pub fn render(&self, color: ColorMode) -> String {
        let styled = color.enabled_for_stdout();
        let mut sections = vec![self.render_body_styled(styled)];

        let warnings = self
            .warnings
            .render_width_styled(self.verbose, styled, self.max_width);
        if !warnings.is_empty() {
            sections.push(warnings);
        }

        let next = render_next_styled(&self.next_cmds, styled, self.max_width);
        if !next.is_empty() {
            sections.push(next);
        }

        let mut out = sections.join("\n\n");
        out.push('\n');
        out
    }

    /// Renders only the stdout result part (headline, tables, notes, `Next:`),
    /// omitting warnings.
    pub fn render_stdout(&self, color: ColorMode) -> String {
        let styled = color.enabled_for_stdout();
        let mut sections = vec![self.render_body_styled(styled)];
        let next = render_next_styled(&self.next_cmds, styled, self.max_width);
        if !next.is_empty() {
            sections.push(next);
        }
        let mut out = sections.join("\n\n");
        out.push('\n');
        out
    }

    /// Renders only the grouped warnings (intended for `stderr`).
    pub fn render_warnings(&self, color: ColorMode) -> String {
        self.warnings
            .render_width(self.verbose, color, self.max_width)
    }

    /// Writes results (headline, tables, notes, `Next:`) to `stdout` and
    /// grouped warnings to `stderr`, flushing between parts so interactive
    /// terminals see result -> warnings -> `Next:` while redirected streams
    /// stay cleanly separated.
    pub fn write_split(
        &self,
        stdout: &mut impl Write,
        stderr: &mut impl Write,
        stdout_color: ColorMode,
        stderr_color: ColorMode,
    ) -> io::Result<()> {
        let out_styled = stdout_color.enabled_for_stdout();
        let err_styled = stderr_color.enabled_for_stderr();

        let body = self.render_body_styled(out_styled);
        writeln!(stdout, "{body}")?;
        stdout.flush()?;

        let warnings = self
            .warnings
            .render_width_styled(self.verbose, err_styled, self.max_width);
        if !warnings.is_empty() {
            writeln!(stderr, "{warnings}")?;
            stderr.flush()?;
        }

        let next = render_next_styled(&self.next_cmds, out_styled, self.max_width);
        if !next.is_empty() {
            writeln!(stdout, "\n{next}")?;
            stdout.flush()?;
        }

        Ok(())
    }

    /// Prints results to `stdout` and warnings to `stderr`, auto-detecting TTY
    /// and `NO_COLOR` independently for each stream.
    pub fn print(&self) -> io::Result<()> {
        let mut out = io::stdout().lock();
        let mut err = io::stderr().lock();
        self.write_split(
            &mut out,
            &mut err,
            ColorMode::for_stdout(),
            ColorMode::for_stderr(),
        )
    }
}

/// Writes grouped warnings to `stderr`, respecting `NO_COLOR` and `stderr` TTY.
pub fn eprint_warnings(bag: &WarningBag, verbose: bool) -> io::Result<()> {
    let text = bag.render(verbose, ColorMode::for_stderr());
    if text.is_empty() {
        return Ok(());
    }
    let mut err = io::stderr().lock();
    writeln!(err, "{text}")
}

/// Writes an actionable error (what / why / fix commands) to `stderr`,
/// respecting `NO_COLOR` and `stderr` TTY.
pub fn eprint_error<S: AsRef<str>>(what: &str, why: &str, fix_cmds: &[S]) -> io::Result<()> {
    let text = format_error(what, why, fix_cmds, ColorMode::for_stderr());
    let mut err = io::stderr().lock();
    writeln!(err, "{text}")
}

/// Writes a quiet diagnostic line to `stderr` (dim on TTY, plain otherwise,
/// zero emoji, sanitized).
pub fn eprint_status(msg: &str) -> io::Result<()> {
    let safe = sanitize(msg);
    if safe.trim().is_empty() {
        return Ok(());
    }
    let line = apply_tone(safe.trim(), Tone::Dim, ColorMode::Auto.enabled_for_stderr());
    let mut err = io::stderr().lock();
    writeln!(err, "{line}")
}

/// Writes a single unwrapped `! <warning>` line to `stderr`, respecting
/// `NO_COLOR` and `stderr` TTY (never splitting paths or commands across lines).
pub fn eprint_warn(msg: &str) {
    let safe = sanitize(msg);
    let trimmed = safe.trim();
    if trimmed.is_empty() {
        return;
    }
    let line = status_line_styled(Verdict::Warn, trimmed, ColorMode::Auto.enabled_for_stderr());
    let mut err = io::stderr().lock();
    let _ = writeln!(err, "{line}");
}

/// Writes a `Next:` block to `stdout`, respecting `NO_COLOR` and `stdout` TTY.
pub fn print_next<S: AsRef<str>>(commands: &[S]) {
    let text = render_next(commands, ColorMode::for_stdout());
    if !text.is_empty() {
        let mut out = io::stdout().lock();
        let _ = writeln!(out, "\n{text}");
    }
}

/// Writes a `Next:` block to `stderr`, respecting `NO_COLOR` and `stderr` TTY.
pub fn eprint_next<S: AsRef<str>>(commands: &[S]) {
    let text = render_next_styled(
        commands,
        ColorMode::for_stderr().enabled_for_stderr(),
        MAX_WIDTH,
    );
    if !text.is_empty() {
        let mut err = io::stderr().lock();
        let _ = writeln!(err, "\n{text}");
    }
}

/// Quotes one POSIX shell word only when needed, keeping clean paths and flags
/// bare so copy-pasted `Next:` commands stay readable.
///
/// Sanitizes terminal escape sequences and control characters *before* quoting
/// so a subsequent [`sanitize`] pass is a no-op and cannot eat a closing quote.
pub fn shell_quote(word: &str) -> String {
    let safe = sanitize(word);
    let plain = |c: char| {
        c.is_ascii_alphanumeric()
            || matches!(c, '/' | '.' | '-' | '_' | ':' | '=' | '@' | ',' | '+')
    };
    if !safe.is_empty() && safe.chars().all(plain) {
        safe
    } else {
        format!("'{}'", safe.replace('\'', "'\\''"))
    }
}

/// Formats a filesystem path as a copy-paste-safe POSIX shell argument.
pub fn shell_path(path: &std::path::Path) -> String {
    shell_quote(&path.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_mode_pure_resolution() {
        assert!(ColorMode::Auto.resolve(true, false, false));
        assert!(!ColorMode::Auto.resolve(true, true, false));
        assert!(!ColorMode::Auto.resolve(false, false, false));
        assert!(!ColorMode::Auto.resolve(true, false, true));
        assert!(!ColorMode::Never.resolve(true, false, false));
        assert!(ColorMode::Always.resolve(false, true, true));
    }

    #[test]
    fn sanitize_strips_csi_osc_controls_and_bidi() {
        let hostile = "\x1b[31mred\x1b[0m \x1b]0;title\x07\x1b]8;;https://evil.test\x1b\\link\x1b]8;;\x1b\\\u{202e}rtl\x00\x07";
        let safe = sanitize(hostile);
        assert!(!safe.contains('\x1b'));
        assert!(!safe.contains('\u{202e}'));
        assert!(!safe.contains("title"));
        assert!(!safe.contains("https://evil.test"));
        assert!(safe.contains("red"));
        assert!(safe.contains("link"));
        assert!(safe.contains("rtl"));
    }

    #[test]
    fn shell_quote_sanitizes_before_quoting_preventing_escape_breakout() {
        let cmd = format!(
            "lemmata eval --file {} --schema {}",
            shell_quote("a\x1b"),
            shell_quote(";echo PWNED;#")
        );
        let rendered = render_next(&[&cmd], ColorMode::Never);
        assert!(!rendered.contains('\x1b'), "{rendered}");
        assert!(
            rendered.contains("--file a --schema ';echo PWNED;#'"),
            "escape byte must not eat closing quote:\n{rendered}"
        );
        // Single-quoted argument containing a literal single quote + trailing ESC.
        let tricky = shell_quote("o'brien\x1b");
        assert_eq!(tricky, "'o'\\''brien'");
        assert_eq!(sanitize(&tricky), tricky);
    }

    #[test]
    fn display_width_handles_cjk_combining_and_ansi() {
        assert_eq!(display_width("hello"), 5);
        assert_eq!(display_width("\x1b[32m✓\x1b[0m fixed"), 7);
        assert_eq!(display_width("日本語"), 6);
        assert_eq!(display_width("e\u{0301}"), 1);
        assert_eq!(display_width("مرحبا"), 5);
    }

    #[test]
    fn truncate_width_never_exceeds_limit_with_cjk() {
        for limit in 0..=10 {
            let end = truncate_width("日本語テスト文字列", limit, Truncate::End);
            assert!(
                display_width(&end) <= limit,
                "end limit={limit} got {end:?} width={}",
                display_width(&end)
            );
            let mid = truncate_width("日本語テスト文字列", limit, Truncate::Middle);
            assert!(
                display_width(&mid) <= limit,
                "mid limit={limit} got {mid:?} width={}",
                display_width(&mid)
            );
        }
    }
}
