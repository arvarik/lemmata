//! `lemmata guide`, and the notice for the removed `lemmata learn`.

use anyhow::{Result, bail};

use lemmata::cli::{GuideArgs, LearnArgs};

pub fn handle_learn(_: LearnArgs) -> Result<()> {
    bail!(
        "`lemmata learn` was removed in v0.2. Use `lemmata guide` for workflow recipes, and `lemmata guide --samples DIR` for sample data and schemas."
    )
}

pub fn handle_guide(args: GuideArgs) -> Result<()> {
    if let Some(dir) = &args.samples {
        let (written, kept) = lemmata::engine::write_sample_files(dir)?;
        for path in &written {
            println!("✅ Wrote {}", path.display());
        }
        for path in &kept {
            println!("⏭️  Kept existing {}", path.display());
        }
        println!(
            "Run the recipes from {}: `lemmata guide quickstart`",
            dir.display()
        );
        return Ok(());
    }
    if args.json {
        let recipes = lemmata::engine::build_workflow_recipes();
        let filtered: Vec<_> = match args.topic.as_deref() {
            Some(q) => {
                let ql = q.to_lowercase();
                recipes
                    .into_iter()
                    .filter(|r| {
                        r.slug.to_lowercase().contains(&ql) || r.title.to_lowercase().contains(&ql)
                    })
                    .collect()
            }
            None => recipes,
        };
        println!("{}", serde_json::to_string_pretty(&filtered)?);
    } else {
        lemmata::engine::print_workflow_guide(args.topic.as_deref());
    }
    Ok(())
}
