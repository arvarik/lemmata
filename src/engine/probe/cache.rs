//! Embedding cache for probe fits (`--embedding-cache PATH`): the embeddings in a safetensors
//! file at PATH, and a JSON index beside it (`PATH` with extension `index.json`) naming each
//! row by the SHA-256 of the item's state text. A refit embeds only the items not cached yet.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::datasource::DataItem;
use crate::model::ChunkStrategy;

const CACHE_KIND: &str = "lemmata-embedding-cache-v1";

/// What the cached embeddings depend on besides the text.
pub(super) struct Key<'a> {
    pub fingerprint: &'a str,
    pub strategy: ChunkStrategy,
    pub max_len: usize,
}

/// The JSON index: what the embeddings were computed with, and each row's state SHA-256.
#[derive(Serialize, Deserialize)]
struct Index {
    kind: String,
    fingerprint: String,
    strategy: ChunkStrategy,
    max_len: usize,
    keys: Vec<String>,
}

/// Embeddings of `items` in order, with how many were embedded now and how many came from the
/// cache at `path` (none without one). New embeddings are added to the cache.
pub(super) fn embed(
    path: Option<&Path>,
    key: &Key,
    items: &[DataItem],
    embed: impl Fn(&DataItem) -> Result<Vec<f32>> + Sync + Send,
) -> Result<(Vec<Vec<f32>>, usize, usize)> {
    let Some(path) = path else {
        let rows = crate::model::native::map_items(items, &embed);
        return Ok((rows.into_iter().collect::<Result<_>>()?, items.len(), 0));
    };
    let index_path = path.with_extension("index.json");
    let mut index = Index {
        kind: CACHE_KIND.to_string(),
        fingerprint: key.fingerprint.to_string(),
        strategy: key.strategy,
        max_len: key.max_len,
        keys: Vec::new(),
    };
    let mut rows = Vec::new();
    if path.exists() {
        match load(path, &index_path, &index) {
            Some((keys, cached)) => (index.keys, rows) = (keys, cached),
            None => crate::ui::warn(&format!(
                "Ignoring the embedding cache {}: it is unreadable, or holds another model's, chunk strategy's, or window length's embeddings. This fit replaces it.",
                path.display()
            )),
        }
    }
    let mut row_of: HashMap<String, usize> = index
        .keys
        .iter()
        .enumerate()
        .map(|(i, k)| (k.clone(), i))
        .collect();
    let hashes: Vec<String> = items
        .iter()
        .map(|it| crate::engine::dataset::sha256_hex(it.state_text().as_bytes()))
        .collect();
    // Each state missing from the cache, once.
    let mut missing: Vec<usize> = Vec::new();
    for (i, h) in hashes.iter().enumerate() {
        if !row_of.contains_key(h) {
            row_of.insert(h.clone(), index.keys.len() + missing.len());
            missing.push(i);
        }
    }
    let new = crate::model::native::map_items(&missing, |&i| embed(&items[i]));
    for (&i, row) in missing.iter().zip(new) {
        index.keys.push(hashes[i].clone());
        rows.push(row?);
    }
    if !missing.is_empty() {
        save(path, &index_path, &index, &rows)?;
    }
    let out = hashes.iter().map(|h| rows[row_of[h]].clone()).collect();
    Ok((out, missing.len(), items.len() - missing.len()))
}

/// The cached keys and rows, when the index matches `want` and the matrix matches the index.
fn load(path: &Path, index_path: &Path, want: &Index) -> Option<(Vec<String>, Vec<Vec<f32>>)> {
    let index: Index = serde_json::from_str(&std::fs::read_to_string(index_path).ok()?).ok()?;
    if (
        &index.kind,
        &index.fingerprint,
        index.strategy,
        index.max_len,
    ) != (&want.kind, &want.fingerprint, want.strategy, want.max_len)
    {
        return None;
    }
    let tensors = candle_core::safetensors::load(path, &candle_core::Device::Cpu).ok()?;
    let rows = tensors.get("embeddings")?.to_vec2::<f32>().ok()?;
    (rows.len() == index.keys.len()).then_some((index.keys, rows))
}

fn save(path: &Path, index_path: &Path, index: &Index, rows: &[Vec<f32>]) -> Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    let dim = rows.first().map_or(0, Vec::len);
    let matrix =
        candle_core::Tensor::from_vec(rows.concat(), (rows.len(), dim), &candle_core::Device::Cpu)?;
    let nonce = std::time::UNIX_EPOCH.elapsed().map_or(0, |d| d.as_nanos());
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}-{nonce}.tmp", std::process::id()));
    let tmp_path = Path::new(&tmp);
    let write_tensors = || -> Result<()> {
        candle_core::safetensors::save(&HashMap::from([("embeddings", matrix)]), tmp_path)?;
        std::fs::File::open(tmp_path)?.sync_all()?;
        Ok(std::fs::rename(tmp_path, path)?)
    };
    write_tensors().inspect_err(|_| {
        let _ = std::fs::remove_file(tmp_path);
    })?;
    crate::engine::cache::replace_file(index_path, |out| Ok(serde_json::to_writer(out, index)?))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refit_embeds_only_new_items_and_ignores_another_models_cache() {
        let dir = std::env::temp_dir().join(format!("lemmata_embcache_{}", std::process::id()));
        let path = dir.join("embeddings.safetensors");
        let items: Vec<DataItem> = (0..8)
            .map(|i| DataItem::new(format!("i{i}"), serde_json::json!(format!("text {i}")), "t"))
            .collect();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let fake = |item: &DataItem| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(vec![item.state_text().len() as f32, 1.0])
        };
        let key = Key {
            fingerprint: "model-a",
            strategy: ChunkStrategy::TruncatePrefix,
            max_len: 512,
        };

        let (first, new, cached) = embed(Some(&path), &key, &items[..5], fake).unwrap();
        assert_eq!((new, cached), (5, 0));
        // The same items plus 3 new ones: only the 3 are embedded.
        let (all, new, cached) = embed(Some(&path), &key, &items, fake).unwrap();
        assert_eq!((new, cached), (3, 5));
        assert_eq!(all[..5], first[..]);
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 8);

        // Another model's cache is ignored: every item is embedded again.
        let other = Key {
            fingerprint: "model-b",
            ..key
        };
        let (_, new, cached) = embed(Some(&path), &other, &items, fake).unwrap();
        assert_eq!((new, cached), (8, 0));
        // Without a cache, every item is embedded.
        let (_, new, cached) = embed(None, &key, &items, fake).unwrap();
        assert_eq!((new, cached), (8, 0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn save_writes_tensors_and_index_atomically_without_tmp_files() {
        let dir =
            std::env::temp_dir().join(format!("lemmata_embcache_atom_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("embeddings.safetensors");
        let index_path = path.with_extension("index.json");
        let items: Vec<DataItem> = (0..4)
            .map(|i| DataItem::new(format!("i{i}"), serde_json::json!(format!("text {i}")), "t"))
            .collect();
        let fake = |item: &DataItem| Ok(vec![item.state_text().len() as f32, 1.0]);
        let key = Key {
            fingerprint: "model-a",
            strategy: ChunkStrategy::TruncatePrefix,
            max_len: 512,
        };

        embed(Some(&path), &key, &items[..2], fake).unwrap();
        let orig_tensors = std::fs::read(&path).unwrap();
        let orig_index = std::fs::read(&index_path).unwrap();
        let link_tensors = dir.join("tensors.hardlink");
        let link_index = dir.join("index.hardlink");
        std::fs::hard_link(&path, &link_tensors).unwrap();
        std::fs::hard_link(&index_path, &link_index).unwrap();

        // Adding new items must replace both files via temp+rename, leaving hard links intact.
        embed(Some(&path), &key, &items, fake).unwrap();

        assert_eq!(std::fs::read(&link_tensors).unwrap(), orig_tensors);
        assert_eq!(std::fs::read(&link_index).unwrap(), orig_index);
        assert_ne!(std::fs::read(&path).unwrap(), orig_tensors);
        assert_ne!(std::fs::read(&index_path).unwrap(), orig_index);
        let stray_tmp: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|ext| ext == "tmp"))
            .collect();
        assert!(stray_tmp.is_empty(), "stray tmp files: {stray_tmp:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
