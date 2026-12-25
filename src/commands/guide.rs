//! `lemmata guide`.

use anyhow::Result;

use lemmata::cli::GuideArgs;
use lemmata::ui::term::{self, ColorMode, Tone};

pub fn handle_guide(args: GuideArgs) -> Result<()> {
    if let Some(dir) = &args.samples {
        let color = ColorMode::for_stdout();
        let (written, kept) = lemmata::engine::write_sample_files(dir)?;
        println!(
            "{}",
            term::pass(
                &format!(
                    "Sample files ready in {} ({} written, {} kept).",
                    dir.display(),
                    written.len(),
                    kept.len()
                ),
                color
            )
        );
        for path in &written {
            println!("  {} Wrote {}", term::PASS, path.display());
        }
        for path in &kept {
            println!(
                "  {}",
                term::paint(
                    &format!("- Kept existing {}", path.display()),
                    Tone::Dim,
                    color
                )
            );
        }
        println!(
            "\n{}",
            term::render_next(&["lemmata guide quickstart", "lemmata guide data"], color)
        );
        return Ok(());
    }
    if args.json {
        let recipes = lemmata::engine::build_workflow_recipes();
        let filtered: Vec<_> = match args.topic.as_deref() {
            Some(q) if !q.eq_ignore_ascii_case("all") => {
                let ql = q.to_lowercase();
                recipes
                    .into_iter()
                    .filter(|r| {
                        r.slug.to_lowercase().contains(&ql)
                            || r.title.to_lowercase().contains(&ql)
                            || r.goal.to_lowercase().contains(&ql)
                    })
                    .collect()
            }
            _ => recipes,
        };
        println!("{}", serde_json::to_string_pretty(&filtered)?);
    } else {
        lemmata::engine::print_workflow_guide(args.topic.as_deref());
    }
    Ok(())
}
