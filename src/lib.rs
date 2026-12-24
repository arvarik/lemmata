pub mod benchmark;
pub mod cli;
pub mod datasource;
pub mod engine;
pub mod finetune;
pub mod gpu;
pub mod model;
pub mod teacher;

use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use datasource::{DataItem, DataSource, DirectorySource, MemorySource, StdinSource};
use model::{Question, QuestionType};

/// Load question definitions from a JSON file.
/// Format follows the Laya questions dict:
/// {
///   "department": { "type": "choice", "instructions": "...", "criteria": { ... } },
///   "urgency": { "type": "score", "instructions": "...", "criteria": [ ... ] },
///   "churn_risk": { "type": "noul", "instructions": "..." }
/// }
pub fn load_questions_from_file(path: &Path) -> Result<BTreeMap<String, Question>> {
    let file = File::open(path)
        .with_context(|| format!("Failed to open questions schema file: {}", path.display()))?;
    let reader = BufReader::new(file);
    let map: BTreeMap<String, Question> = serde_json::from_reader(reader)
        .with_context(|| format!("Malformed questions schema in: {}", path.display()))?;
    Ok(map)
}

/// Create a single default inline question for CLI usage.
pub fn create_inline_question(
    qtype_str: &str,
    instructions: &str,
    labels_csv: &str,
) -> Result<BTreeMap<String, Question>> {
    let mut map = BTreeMap::new();
    let qtype = match qtype_str.to_lowercase().as_str() {
        "choice" => QuestionType::Choice,
        "score" => QuestionType::Score,
        "noul" | "boolean" | "bool" => QuestionType::Noul,
        other => bail!(
            "Invalid question type '{}'. Options: choice, score, noul",
            other
        ),
    };

    let q = match qtype {
        QuestionType::Choice => {
            let labels: Vec<String> = labels_csv
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            if labels.len() < 2 {
                bail!("Choice questions require at least 2 comma-separated labels");
            }
            Question::new_choice(instructions, labels)
        }
        QuestionType::Score => {
            let levels: Vec<String> = labels_csv
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            Question::new_score(instructions, levels)
        }
        QuestionType::Noul => Question::new_noul(instructions),
    };

    map.insert("classification".to_string(), q);
    Ok(map)
}

/// Resolve the appropriate DataSource based on CLI arguments.
pub fn resolve_data_source(
    data_dir: &Path,
    file: Option<&Path>,
    is_stdin: bool,
    inline_text: Option<&str>,
) -> Result<Box<dyn DataSource>> {
    resolve_data_source_filtered(data_dir, file, is_stdin, inline_text, None, false)
}

/// Resolve the appropriate DataSource based on CLI arguments with optional directory filtering.
/// Its items go through `--trajectory-format` and `--preprocessor` (`datasource::trajectory`).
pub fn resolve_data_source_filtered(
    data_dir: &Path,
    file: Option<&Path>,
    is_stdin: bool,
    inline_text: Option<&str>,
    extensions: Option<&str>,
    no_recursive: bool,
) -> Result<Box<dyn DataSource>> {
    use datasource::trajectory::{Prepared, PreparedFile};
    // Only a file can hold rows that `dataset split` has rewritten already.
    if let (Some(file), None, false) = (file, inline_text, is_stdin) {
        return Ok(Box::new(PreparedFile(file.to_path_buf())));
    }
    let source = raw_data_source(data_dir, is_stdin, inline_text, extensions, no_recursive)?;
    Ok(Box::new(Prepared(source)))
}

fn raw_data_source(
    data_dir: &Path,
    is_stdin: bool,
    inline_text: Option<&str>,
    extensions: Option<&str>,
    no_recursive: bool,
) -> Result<Box<dyn DataSource>> {
    if let Some(text) = inline_text {
        let item = DataItem::new("cli_input", serde_json::json!({ "text": text }), "cli_arg");
        return Ok(Box::new(MemorySource::new("InlineTextSource", vec![item])));
    }

    if is_stdin {
        return Ok(Box::new(StdinSource::new()));
    }

    // Default: ingest from data directory with optional filtering
    let mut dir_source = DirectorySource::new(data_dir);
    if no_recursive {
        dir_source = dir_source.with_recursive(false);
    }
    if let Some(exts_str) = extensions {
        let exts: Vec<String> = exts_str
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        dir_source = dir_source.with_extensions(exts);
    }
    Ok(Box::new(dir_source))
}
