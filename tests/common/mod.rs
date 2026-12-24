//! The `lemmata` commands that the documentation shows, and the check that each one parses.

use clap::error::{ContextKind, ContextValue, ErrorKind};
use clap::{CommandFactory, Parser};
use lemmata::cli::Cli;
use std::process::Command;

/// Split a documented command into words, honoring single and double quotes. Stops at a pipe,
/// a redirect, or a shell comment, because those belong to the shell, not to lemmata.
fn shell_words(command: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut word = String::new();
    let mut quote = None;
    let mut started = false;
    for c in command.chars() {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), c) => word.push(c),
            (None, '"' | '\'') => {
                quote = Some(c);
                started = true;
            }
            (None, c) if c.is_whitespace() => {
                if started {
                    words.push(std::mem::take(&mut word));
                    started = false;
                }
            }
            (None, c) => {
                word.push(c);
                started = true;
            }
        }
    }
    if started {
        words.push(word);
    }
    let end = words
        .iter()
        .position(|w| {
            w == "|" || w == "&&" || w == "#" || w.starts_with('>') || w.starts_with("2>")
        })
        .unwrap_or(words.len());
    words.truncate(end);
    words
}

fn strings(v: &serde_json::Value, out: &mut Vec<String>) {
    match v {
        serde_json::Value::String(s) => out.push(s.clone()),
        serde_json::Value::Array(a) => a.iter().for_each(|x| strings(x, out)),
        serde_json::Value::Object(o) => o.values().for_each(|x| strings(x, out)),
        _ => {}
    }
}

/// The lines of the `--help` page of `cmd` and of each command below it.
fn help_lines(cmd: &clap::Command, lines: &mut Vec<String>) {
    let page = cmd.clone().render_long_help().to_string();
    lines.extend(page.lines().map(|line| line.trim().to_string()));
    for sub in cmd.get_subcommands() {
        help_lines(sub, lines);
    }
}

/// Every `lemmata ...` command in the README, in `lemmata guide`, in the lessons, and in `--help`.
pub fn documented_commands() -> Vec<String> {
    use lemmata::engine::{
        CurriculumPhase, build_all_quiz_questions, build_glossary, build_phase_lesson,
        build_reading_list,
    };

    let mut texts = Vec::new();
    for phase in CurriculumPhase::all() {
        strings(
            &serde_json::to_value(build_phase_lesson(phase)).unwrap(),
            &mut texts,
        );
    }
    strings(&serde_json::to_value(build_glossary()).unwrap(), &mut texts);
    strings(
        &serde_json::to_value(build_all_quiz_questions()).unwrap(),
        &mut texts,
    );
    strings(
        &serde_json::to_value(build_reading_list(None)).unwrap(),
        &mut texts,
    );

    let guide = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .arg("guide")
        .output()
        .unwrap();
    let guide = String::from_utf8(guide.stdout).unwrap();
    texts.extend(guide.lines().map(|line| line.trim().to_string()));
    help_lines(&Cli::command(), &mut texts);

    let readme = std::fs::read_to_string("README.md").unwrap();
    let mut in_block = false;
    let mut pending = String::new();
    for line in readme.lines() {
        if line.trim_start().starts_with("```") {
            in_block = !in_block;
            continue;
        }
        if in_block {
            pending.push_str(line.trim_end().trim_end_matches('\\'));
            pending.push(' ');
            if !line.trim_end().ends_with('\\') {
                texts.push(std::mem::take(&mut pending).trim().to_string());
            }
        } else {
            // In prose, only inline code is a command.
            texts.extend(
                line.split('`')
                    .skip(1)
                    .step_by(2)
                    .map(|span| format!("`{span}`")),
            );
        }
    }

    let mut commands = Vec::new();
    for text in &texts {
        // The container image runs lemmata.
        let text = text.replace(
            "docker run --rm ghcr.io/arvarik/lemmata:latest ",
            "lemmata ",
        );
        if text.starts_with("lemmata ") {
            commands.extend(
                text.split(" / ")
                    .filter(|c| c.starts_with("lemmata "))
                    .map(str::to_string),
            );
        }
        let piped = text.split('|').skip(1).map(str::trim_start);
        let inline = text.split('`').skip(1).step_by(2);
        commands.extend(
            piped
                .chain(inline)
                .filter(|part| part.starts_with("lemmata "))
                .map(str::to_string),
        );
    }
    commands
}

/// Why a documented command does not parse. Prose may name a command without its required
/// values, so those errors pass.
pub fn parse_error(command: &str) -> Option<String> {
    let err = Cli::try_parse_from(shell_words(command)).err()?;
    let no_value = ContextValue::String(String::new());
    match err.kind() {
        ErrorKind::DisplayHelp
        | ErrorKind::DisplayVersion
        | ErrorKind::MissingRequiredArgument
        | ErrorKind::MissingSubcommand
        | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand => None,
        ErrorKind::InvalidValue if err.get(ContextKind::InvalidValue) == Some(&no_value) => None,
        _ => Some(format!(
            "{command}\n    {}",
            err.to_string().lines().next().unwrap_or("")
        )),
    }
}
