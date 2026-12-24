//! `lemmata cache`.

use anyhow::Result;
use comfy_table::Table;

use lemmata::cli::{CacheArgs, CacheCommands};

pub fn handle_cache(args: CacheArgs) -> Result<()> {
    let dir = lemmata::engine::cache_dir();
    match args.action {
        CacheCommands::Stats { json } => {
            let files = lemmata::engine::cache_summary(&dir)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&files)?);
                return Ok(());
            }
            println!("📦 Decision cache: {}", dir.display());
            if files.is_empty() {
                println!("   Empty. `classify --cache` and `taxonomy run --cache` fill it.");
                return Ok(());
            }
            let mut table = Table::new();
            table.set_header(vec!["Model fingerprint", "Decisions", "Size"]);
            for f in &files {
                table.add_row(vec![
                    f.fingerprint[..16].to_string(),
                    f.entries.to_string(),
                    format!("{:.1} KB", f.bytes as f64 / 1024.0),
                ]);
            }
            println!("{table}");
            println!(
                "   {} files. A model, setting, or calibration change starts a new file.",
                files.len()
            );
        }
        CacheCommands::Clear => {
            let removed = lemmata::engine::clear_cache(&dir)?;
            println!("🧹 Deleted {removed} cache files from {}", dir.display());
        }
    }
    Ok(())
}
