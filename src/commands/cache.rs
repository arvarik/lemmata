//! `lemmata cache`.

use anyhow::Result;

use lemmata::cli::{CacheArgs, CacheCommands};
use lemmata::ui::term::{self, ColorMode, Column, Report, Table, Verdict};

pub fn handle_cache(args: CacheArgs) -> Result<()> {
    let dir = lemmata::engine::cache_dir();
    match args.action {
        CacheCommands::Stats { json } => {
            let files = lemmata::engine::cache_summary(&dir)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&files)?);
                return Ok(());
            }
            if files.is_empty() {
                Report::status(
                    Verdict::Pass,
                    format!("Decision cache at {} is empty.", dir.display()),
                )
                .note("Pass --cache to `lemmata classify` or `lemmata taxonomy run` to fill it.")
                .print()?;
                return Ok(());
            }
            let total_entries: usize = files.iter().map(|f| f.entries).sum();
            let total_bytes: u64 = files.iter().map(|f| f.bytes).sum();
            let mut table = Table::new([
                Column::left("Fingerprint"),
                Column::right("Decisions"),
                Column::right("Size"),
            ]);
            for f in &files {
                table.row([
                    f.fingerprint[..f.fingerprint.len().min(16)].to_string(),
                    term::fmt_count(f.entries as u64),
                    term::fmt_bytes(f.bytes),
                ]);
            }
            Report::status(
                Verdict::Pass,
                format!(
                    "Decision cache: {} files, {} decisions ({}).",
                    files.len(),
                    term::fmt_count(total_entries as u64),
                    term::fmt_bytes(total_bytes)
                ),
            )
            .table(table)
            .note(format!("Directory: {}", dir.display()))
            .note("A model, setting, or calibration change starts a new file.")
            .next_cmd("lemmata cache clear")
            .print()?;
        }
        CacheCommands::Clear => {
            let removed = lemmata::engine::clear_cache(&dir)?;
            println!(
                "{}",
                term::pass(
                    &format!("Deleted {removed} cache files from {}.", dir.display()),
                    ColorMode::for_stdout()
                )
            );
        }
    }
    Ok(())
}
