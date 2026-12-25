//! What a person watches and reads: the live training dashboard ([`progress`]), the shared HTML
//! report kit ([`html`]), and the training report ([`report_html`]).

pub mod html;
pub mod progress;
pub mod report_html;
pub mod term;

/// `s` as one line of plain text: terminal escape sequences go, and every other control character
/// becomes a space, also those that turn the text after them around. Names and messages come from
/// files and remote machines, and a terminal obeys what it is sent.
pub fn clean(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            // `ESC [ … letter`, a colour or a cursor move, or else `ESC` and one character.
            if chars.next() == Some('[') {
                chars.by_ref().find(|c| ('@'..='~').contains(c));
            }
        } else {
            let turns = matches!(c, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
            out.push(if c.is_control() || turns { ' ' } else { c });
        }
    }
    out
}

/// Prints a warning as one line of plain text: it can quote an id or a text from a data file.
pub fn warn(warning: &str) {
    eprintln!("⚠️  {}", clean(warning));
}

/// `s` in at most `max` characters. The middle goes, because the names in a sweep often differ
/// only at their end.
pub(crate) fn shorten(s: &str, max: usize) -> String {
    let n = s.chars().count();
    if n <= max {
        return s.to_string();
    }
    let tail = max.saturating_sub(1) / 2;
    let head = s.chars().take(max.saturating_sub(1 + tail));
    head.chain(['…']).chain(s.chars().skip(n - tail)).collect()
}

/// A duration as `mm:ss`, or `h:mm:ss` from one hour on.
pub(crate) fn clock(secs: f64) -> String {
    let s = secs as u64;
    match (s / 3600, s / 60 % 60, s % 60) {
        (0, m, s) => format!("{m:02}:{s:02}"),
        (h, m, s) => format!("{h}:{m:02}:{s:02}"),
    }
}
