use anyhow::{Result, bail};
use std::collections::BTreeMap;
use std::path::PathBuf;

use super::file::read_whole_file;
use super::traits::{DataItem, DataSource};
use super::trajectory::prepare_file_items;
use crate::engine::dataset::{
    ImportConfig, Loader, ROW_EXTENSIONS, collect_sorted_files, unpacked,
};
use crate::model::Question;
use crate::ui::warn;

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
            extensions: ROW_EXTENSIONS
                .iter()
                .chain(&["txt", "md"])
                .map(|ext| ext.to_string())
                .collect(),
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

    fn read(&self, questions: Option<&BTreeMap<String, Question>>) -> Result<Vec<DataItem>> {
        let dir = &self.dir_path;
        if !dir.exists() {
            bail!("Directory does not exist: {}", dir.display());
        }
        if !dir.is_dir() {
            bail!("Path is not a directory: {}", dir.display());
        }

        let mut warnings = Vec::new();
        let files = collect_sorted_files(dir, self.recursive, &self.extensions, &mut warnings)?;
        if files.is_empty() {
            eprintln!(
                "Notice: No data files matching {:?} found in {}",
                self.extensions,
                dir.display()
            );
        }
        let config = ImportConfig::reading(questions);
        let mut loader = Loader::new(&config, files.len() > 1);
        loader.report.warnings = warnings;
        let mut all_items = Vec::new();
        for path in files {
            match read_whole_file(&mut loader, &path) {
                Ok(mut items) => {
                    if self.prepared {
                        items = prepare_file_items(&path, items)?;
                    }
                    all_items.extend(items);
                }
                // A folder can hold other files too, but half an archive is half a data set.
                Err(e) if unpacked(&path).1.is_none() => {
                    warn(&format!("Skipping file {}: {e:#}", path.display()));
                }
                Err(e) => return Err(e),
            }
        }
        loader.report.warn();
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

    fn files(&self) -> Vec<PathBuf> {
        // It guards the paths of outputs. A folder that cannot be read stops the reading itself.
        let (dir, ignored) = (&self.dir_path, &mut Vec::new());
        collect_sorted_files(dir, self.recursive, &self.extensions, ignored).unwrap_or_default()
    }
}
