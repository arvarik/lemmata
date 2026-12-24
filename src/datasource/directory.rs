use anyhow::{Result, bail};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::file::FileSource;
use super::traits::{DataItem, DataSource};
use super::trajectory::prepare_file_items;
use crate::model::Question;

/// Ingests data from an entire directory (e.g. the gitignored `data/` folder).
pub struct DirectorySource {
    dir_path: PathBuf,
    recursive: bool,
    extensions: Vec<String>,
    prepared: bool,
}

impl DirectorySource {
    pub fn new(dir_path: impl Into<PathBuf>) -> Self {
        Self {
            dir_path: dir_path.into(),
            recursive: true,
            extensions: vec![
                "json".into(),
                "jsonl".into(),
                "csv".into(),
                "txt".into(),
                "md".into(),
            ],
            prepared: false,
        }
    }

    /// The rows of each file go through [`prepare_file_items`]: a split's files may hold the
    /// rewrite already.
    pub fn prepared(mut self) -> Self {
        self.prepared = true;
        self
    }

    pub fn with_recursive(mut self, recursive: bool) -> Self {
        self.recursive = recursive;
        self
    }

    pub fn with_extensions(mut self, extensions: Vec<String>) -> Self {
        self.extensions = extensions;
        self
    }

    fn collect_files(&self, dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(read_dir) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<_> = read_dir.filter_map(|e| e.ok()).collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            // `dataset split` writes its record beside the rows.
            if name_str.starts_with('.')
                || name_str == "target"
                || name_str == "dataset_manifest.json"
            {
                continue;
            }
            let path = entry.path();
            if path.is_dir() {
                if self.recursive {
                    self.collect_files(&path, out);
                }
            } else if path.is_file() {
                out.push(path);
            }
        }
    }

    fn read(&self, questions: Option<&BTreeMap<String, Question>>) -> Result<Vec<DataItem>> {
        let dir = &self.dir_path;
        if !dir.exists() {
            bail!("Directory does not exist: {}", dir.display());
        }
        if !dir.is_dir() {
            bail!("Path is not a directory: {}", dir.display());
        }

        let mut files = Vec::new();
        self.collect_files(dir, &mut files);

        let mut all_items = Vec::new();
        let mut file_count = 0;

        for path in files {
            let matches_ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|ext| {
                    self.extensions
                        .iter()
                        .any(|allowed| allowed.eq_ignore_ascii_case(ext))
                })
                .unwrap_or(false);

            if matches_ext {
                match FileSource::parse_file_for(&path, questions) {
                    Ok(mut items) => {
                        file_count += 1;
                        if self.prepared {
                            items = prepare_file_items(&path, items)?;
                        }
                        all_items.extend(items);
                    }
                    Err(err) => {
                        eprintln!("⚠️  Skipping file {}: {}", path.display(), err);
                    }
                }
            }
        }

        if all_items.is_empty() && file_count == 0 {
            eprintln!(
                "Notice: No data files matching {:?} found in {}",
                self.extensions,
                dir.display()
            );
        }

        Ok(all_items)
    }
}

impl DataSource for DirectorySource {
    fn name(&self) -> &str {
        "DirectorySource"
    }

    fn read_items(&self) -> Result<Vec<DataItem>> {
        self.read(None)
    }

    fn read_items_for(&self, questions: &BTreeMap<String, Question>) -> Result<Vec<DataItem>> {
        self.read(Some(questions))
    }
}
