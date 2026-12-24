//! The `lemmata` commands that the documentation shows, and the check that each one parses.

use clap::CommandFactory;
use clap::error::{ContextKind, ContextValue, ErrorKind};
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

/// The lines of the `--help` page of `cmd` and of each command below it.
fn help_lines(cmd: &clap::Command, lines: &mut Vec<String>) {
    let page = cmd.clone().render_long_help().to_string();
    lines.extend(page.lines().map(|line| line.trim().to_string()));
    for sub in cmd.get_subcommands() {
        help_lines(sub, lines);
    }
}

/// Every `lemmata ...` command in the README, in `lemmata guide`, and in `--help`. One from inline
/// code keeps its backticks.
pub fn documented_commands() -> Vec<String> {
    let guide = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .arg("guide")
        .output()
        .unwrap();
    let guide = String::from_utf8(guide.stdout).unwrap();
    let mut lines: Vec<String> = guide.lines().map(|l| l.trim().to_string()).collect();
    help_lines(&Cli::command(), &mut lines);

    let readme = std::fs::read_to_string("README.md").unwrap();
    let mut prose = Vec::new();
    let mut in_block = false;
    let mut pending = String::new();
    for line in readme.lines() {
        if line.trim_start().starts_with("```") {
            in_block = !in_block;
        } else if in_block {
            // A backslash at the end joins the next line.
            pending.push_str(line.trim_end().trim_end_matches('\\'));
            pending.push(' ');
            if !line.trim_end().ends_with('\\') {
                lines.push(std::mem::take(&mut pending).trim().to_string());
            }
        } else {
            prose.push(line.to_string());
        }
    }

    let is_command = |text: &&str| text.starts_with("lemmata ");
    let mut commands = Vec::new();
    for line in &lines {
        // The container image runs lemmata.
        let line = line.replace(
            "docker run --rm ghcr.io/arvarik/lemmata:latest ",
            "lemmata ",
        );
        let piped = line.split('|').skip(1).map(str::trim_start);
        let shell = std::iter::once(line.as_str()).chain(piped);
        commands.extend(shell.filter(is_command).map(str::to_string));
    }
    for text in lines.iter().chain(&prose) {
        let inline = text.split('`').skip(1).step_by(2);
        commands.extend(inline.filter(is_command).map(|code| format!("`{code}`")));
    }
    commands
}

/// Why a documented command is wrong: it does not parse, or it was removed, so `--help` hides it.
/// Inline code may name a command or a flag without its value.
pub fn parse_error(command: &str) -> Option<String> {
    let cli = Cli::command();
    let words = shell_words(command.trim_matches('`'));
    let err = match cli.clone().try_get_matches_from(words) {
        Ok(matches) => {
            let (mut cmd, mut args) = (&cli, &matches);
            while let Some((name, below)) = args.subcommand() {
                (cmd, args) = (cmd.find_subcommand(name)?, below);
                if cmd.is_hide_set() {
                    return Some(format!("{command}\n    this command is hidden"));
                }
            }
            return None;
        }
        Err(err) => err,
    };
    let reason = err.to_string();
    let inline = command.starts_with('`');
    let passes = match err.kind() {
        ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => true,
        // The README exports LEMMATA_ATTEST_KEY before the command that needs it.
        ErrorKind::MissingRequiredArgument => inline || reason.contains("--secret-key"),
        ErrorKind::MissingSubcommand | ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand => {
            inline
        }
        ErrorKind::InvalidValue => {
            let no_value = ContextValue::String(String::new());
            inline && err.get(ContextKind::InvalidValue) == Some(&no_value)
        }
        _ => false,
    };
    (!passes).then(|| format!("{command}\n    {}", reason.lines().next().unwrap_or("")))
}
