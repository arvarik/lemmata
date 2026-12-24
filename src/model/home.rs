//! Where checkpoints live on disk.
//!
//! Every reader of a named checkpoint (a slug such as `english`, or `hf:<org>/<repo>`) and every
//! download ask [`checkpoint_dir`], so all commands agree on one copy. A path given to `-c` is
//! used as it is.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

use anyhow::{Result, bail};

use super::adapter::sha256_file;
use super::hub::SourceRecord;

static MODELS_DIR: OnceLock<PathBuf> = OnceLock::new();

/// `--models-dir`: the one directory that holds every checkpoint. Later calls have no effect.
pub fn set_models_dir(dir: Option<PathBuf>) {
    if let Some(dir) = dir {
        let _ = MODELS_DIR.set(dir);
    }
}

/// What `--models-dir` gave. Another lemmata process that this one starts needs it too.
pub fn models_dir() -> Option<&'static Path> {
    MODELS_DIR.get().map(PathBuf::as_path)
}

/// The directories that can hold checkpoints, in lookup order. `--models-dir`, else
/// `$LEMMATA_MODELS_DIR`, is the only one. Without them: `./models`, then
/// `$XDG_CACHE_HOME/lemmata/models` or `~/.cache/lemmata/models`.
pub fn model_homes() -> Vec<PathBuf> {
    homes(models_dir(), |name| std::env::var_os(name))
}

fn homes(flag: Option<&Path>, env: impl Fn(&str) -> Option<OsString>) -> Vec<PathBuf> {
    let var = |name: &str| env(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    if let Some(dir) = flag
        .map(Path::to_path_buf)
        .or_else(|| var("LEMMATA_MODELS_DIR"))
    {
        return vec![dir];
    }
    let cache = var("XDG_CACHE_HOME").or_else(|| var("HOME").map(|home| home.join(".cache")));
    std::iter::once(PathBuf::from("models"))
        .chain(cache.map(|dir| dir.join("lemmata").join("models")))
        .collect()
}

const WEIGHTS: [&str; 2] = ["model.safetensors", "model.safetensors.index.json"];

/// What an interrupted download can have, or a checkpoint that only its calibration is kept of.
pub(super) const CONFIGS: [&str; 4] = [
    "config.json",
    "encoder/config.json",
    "rl_agent_config.json",
    "lemmata_calibration.json",
];

/// Whether `dir` is in the `./models` where lemmata looks although the user named no place. It is
/// part of the current folder, which can be the project of someone else.
pub fn is_unnamed(dir: &Path) -> bool {
    let named = std::env::var_os("LEMMATA_MODELS_DIR").is_some_and(|dir| !dir.is_empty());
    !named && models_dir().is_none() && dir.starts_with("models")
}

/// The copy of `name` in `./models` that lemmata does not take by that name: a Python worker loads
/// it, and `--trust-remote-code` is not for what the current folder brings (see [`is_unnamed`]).
pub fn passed_over(name: &str) -> Option<PathBuf> {
    let dir = Path::new("models").join(name);
    (is_unnamed(&dir) && super::worker::loads(name, &dir)).then_some(dir)
}

/// What to tell a user who looks for `name`, when the only copy is one that is [`passed_over`].
pub fn passed_over_hint(name: &str) -> String {
    passed_over(name).map_or_else(String::new, |dir| {
        format!(
            " lemmata does not take the copy in {} by this name: the current folder can be the project of someone else, and the Python code of a model can do everything that you can do. If you trust that copy, name it by its path, or pass `--models-dir models`.",
            dir.display()
        )
    })
}

/// The directory of the checkpoint `name`, such as `laya/multilingual` or `hf/<org>--<repo>`: in
/// the first home that has it complete, else in part, else in the last home. A download goes to
/// the same directory. A copy that is [`passed_over`] does not count.
pub fn checkpoint_dir(name: &str) -> PathBuf {
    let mut dirs: Vec<PathBuf> = model_homes().iter().map(|home| home.join(name)).collect();
    if dirs.len() > 1 && passed_over(name).is_some() {
        dirs.remove(0);
    }
    // Only the files of `dir` itself count: a folder in it can be another checkpoint.
    let has = |dir: &Path, files: &[&str]| files.iter().any(|file| dir.join(file).exists());
    // lemmata's record of a download is written last. Weights alone cannot be loaded, and the
    // calibration, the last of the configs, does not describe a model.
    let complete = |dir: &PathBuf| {
        has(dir, &[SourceRecord::FILE]) || (has(dir, &WEIGHTS) && has(dir, &CONFIGS[..3]))
    };
    let in_part = |dir: &PathBuf| has(dir, &WEIGHTS) || has(dir, &CONFIGS);
    let found = dirs.iter().position(complete);
    let found = found.or_else(|| dirs.iter().position(in_part));
    dirs.swap_remove(found.unwrap_or(dirs.len() - 1))
}

/// Whether `dir`, with its symlinks followed, is in a Hugging Face cache: `huggingface/hub`, or a
/// `models--<org>--<repo>` folder wherever the cache is. Every project of the user reads those
/// files, so lemmata never writes there.
pub fn in_hf_cache(dir: &Path) -> bool {
    let typed = std::path::absolute(dir).unwrap_or_else(|_| dir.to_path_buf());
    // A directory that does not exist yet will be made in the nearest one that does.
    let real = typed.ancestors().find_map(|d| d.canonicalize().ok());
    [Some(&typed), real.as_ref()]
        .into_iter()
        .flatten()
        .any(|path| {
            let names: Vec<_> = path.iter().map(|name| name.to_string_lossy()).collect();
            names.iter().any(|name| name.starts_with("models--"))
                || names
                    .windows(2)
                    .any(|w| w[0] == "huggingface" && w[1] == "hub")
        })
}

/// The commit and the folder of `repo_id` that the files in `dir` came from, so that a training
/// host downloads the same ones. `None` when no download recorded them, or they are from another
/// repo, which has other commits.
pub fn pinned_source(dir: &Path, repo_id: &str) -> Option<(String, String)> {
    if dir.join(SourceRecord::FILE).exists() {
        return SourceRecord::load(dir)
            .filter(|source| source.repo_id.eq_ignore_ascii_case(repo_id))
            .map(|source| (source.revision, source.subfolder));
    }
    let (commit, _) = hf_cli_record(dir, "config.json")?;
    // An update that was cut leaves the weights of the older commit.
    let is_whole = hf_cli_record(dir, "model.safetensors").is_none_or(|(of, _)| of == commit);
    is_whole.then(|| (commit, String::new()))
}

/// What the Hugging Face CLI recorded when it downloaded the file `name` into `dir`: its commit,
/// and the SHA-256 of a large file.
pub fn hf_cli_record(dir: &Path, name: &str) -> Option<(String, Option<String>)> {
    let meta = dir.join(format!(".cache/huggingface/download/{name}.metadata"));
    let meta = std::fs::read_to_string(meta).ok()?;
    let mut lines = meta.lines().map(str::to_ascii_lowercase);
    let is_hex =
        |text: &String, len| text.len() == len && text.bytes().all(|b| b.is_ascii_hexdigit());
    let commit = lines.next().filter(|text| is_hex(text, 40))?;
    Some((commit, lines.next().filter(|text| is_hex(text, 64))))
}

/// The SHA-256 of `model.safetensors` in `dir`, from the record of its download. `None` without a
/// record, or when the weights were written after it, so that it does not describe them.
pub fn recorded_weights(dir: &Path) -> Option<String> {
    if is_newer_than_record(dir, WEIGHTS[0])? {
        return None;
    }
    SourceRecord::load(dir)?.files.remove(WEIGHTS[0])
}

/// Whether the file `name` in `dir` was written after the record of its download. `None` when one
/// of the two is not there.
pub(super) fn is_newer_than_record(dir: &Path, name: &str) -> Option<bool> {
    let written = |name: &str| dir.join(name).metadata().ok()?.modified().ok();
    Some(written(name)? > written(SourceRecord::FILE)?)
}

/// What a cache of computed results keeps of the weights in `dir`: the SHA-256 that their download
/// recorded, else their size and time, so that each new file counts as other weights. A retrained
/// model has the header of the old one, so the header cannot tell them apart.
pub fn weights_stamp(dir: &Path) -> Option<String> {
    recorded_weights(dir).or_else(|| {
        let file = dir.join(WEIGHTS[0]).metadata().ok()?;
        Some(format!("{}|{:?}", file.len(), file.modified().ok()))
    })
}

/// The SHA-256 of the weights in `dir`: the one that their download recorded, else the one of the
/// file. A process reads each file once, because a climb loads one base many times.
pub fn weights_sha256(dir: &Path) -> Option<String> {
    static READ: Mutex<BTreeMap<(PathBuf, String), Option<String>>> = Mutex::new(BTreeMap::new());
    recorded_weights(dir).or_else(|| {
        let file = (dir.to_path_buf(), weights_stamp(dir)?);
        let mut read = READ.lock().unwrap_or_else(PoisonError::into_inner);
        let sha256 = || sha256_file(&dir.join(WEIGHTS[0])).ok();
        read.entry(file).or_insert_with(sha256).clone()
    })
}

/// Refuse to write into `dir` when it is in a Hugging Face cache (see [`in_hf_cache`]).
pub fn refuse_hf_cache(dir: &Path) -> Result<()> {
    if in_hf_cache(dir) {
        bail!(
            "{} is in the Hugging Face cache, which other projects share and lemmata never writes to. Choose another directory.",
            dir.display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_explicit_models_dir_is_the_only_home() {
        let find = |flag: Option<&str>, vars: &[(&str, &str)]| {
            homes(flag.map(Path::new), |name| {
                let value = vars.iter().find(|(var, _)| *var == name)?.1;
                Some(value.into())
            })
        };
        let all = [
            ("LEMMATA_MODELS_DIR", "/env"),
            ("XDG_CACHE_HOME", "/xdg"),
            ("HOME", "/home/me"),
        ];
        assert_eq!(find(Some("flag"), &all), [Path::new("flag")]);
        assert_eq!(find(None, &all), [Path::new("/env")]);
        assert_eq!(
            find(None, &all[1..]),
            [Path::new("models"), Path::new("/xdg/lemmata/models")]
        );
        assert_eq!(
            find(None, &all[2..]),
            [
                Path::new("models"),
                Path::new("/home/me/.cache/lemmata/models")
            ]
        );
        // An empty variable is not set, and without a home directory only `./models` is left.
        let empty = [("LEMMATA_MODELS_DIR", ""), ("XDG_CACHE_HOME", "")];
        assert_eq!(find(None, &empty), [Path::new("models")]);
    }

    #[test]
    fn the_hugging_face_cache_is_known_by_its_layout() {
        for inside in [
            "/home/me/.cache/huggingface/hub",
            "/home/me/.cache/huggingface/hub/laya",
            "/scratch/hf/models--acme--enc/snapshots/0123/multilingual",
        ] {
            assert!(in_hf_cache(Path::new(inside)), "{inside}");
        }
        for outside in ["models/hf/acme--enc", "/home/me/.cache/lemmata/models/laya"] {
            assert!(!in_hf_cache(Path::new(outside)), "{outside}");
        }
    }

    #[test]
    fn a_base_is_pinned_to_the_commit_that_was_downloaded() {
        let dir = std::env::temp_dir().join(format!("lemmata_pinned_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let meta = dir.join(".cache/huggingface/download");
        std::fs::create_dir_all(&meta).unwrap();
        let pinned = |repo: &str| pinned_source(&dir, repo);
        assert_eq!(pinned("acme/enc"), None);

        let (old, new) = ("a".repeat(40), "b".repeat(40));
        std::fs::write(
            meta.join("config.json.metadata"),
            format!("{old}\n\"etag\"\n1.5\n"),
        )
        .unwrap();
        assert_eq!(pinned("acme/enc"), Some((old, String::new())));
        // An update of these files that was cut: the weights are of another commit.
        let weights = meta.join("model.safetensors.metadata");
        std::fs::write(weights, format!("{new}\n\"etag\"\n1.5\n")).unwrap();
        assert_eq!(pinned("acme/enc"), None);

        // lemmata's own download replaced those files, so its record is the one that counts.
        let record = |repo: &str| {
            let record = serde_json::json!({"schema_version": 1, "repo_id": repo, "subfolder": "sub",
                "revision": new, "downloaded_at_utc": "", "files": {}});
            std::fs::write(dir.join(SourceRecord::FILE), record.to_string()).unwrap();
        };
        record("acme/enc");
        assert_eq!(pinned("acme/enc"), Some((new.clone(), "sub".to_string())));
        record("acme/other");
        assert_eq!(pinned("acme/enc"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
