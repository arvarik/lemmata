//! A blocking client for the Hugging Face Hub, with no Python and no `hf` CLI.
//!
//! [`Hub::plan`] pins a repo to one commit, reads its configs, and picks the files that lemmata
//! reads, before any weight is fetched. [`Hub::download`] fetches that plan: it resumes, checks
//! every file, and writes `lemmata_source.json` last, so that file means a complete download.
//!
//! ```no_run
//! use lemmata::model::{HfRepo, hub::Hub};
//! # fn main() -> anyhow::Result<()> {
//! let hub = Hub::from_env()?;
//! let repo = HfRepo::parse("hf:convaiinnovations/laya")?.expect("an hf: spec");
//! let plan = hub.plan(&repo, "main", "multilingual", false)?;
//! println!("{} files, {} bytes at {}", plan.files.len(), plan.total_bytes(), plan.commit);
//! let source = hub.download(&plan, "models/laya/multilingual".as_ref())?;
//! assert_eq!(source.revision, plan.commit);
//! # Ok(()) }
//! ```
//!
//! [`Hub::push`] is the only call that writes to the Hub.
//!
//! What the network sends is untrusted. File names, sizes, and redirects are checked here, text
//! from a server is not shown as it came, and the access token goes to the endpoint's own
//! origin only.

use anyhow::{Context, Result, anyhow, bail};
use indicatif::{HumanBytes, ProgressBar, ProgressFinish, ProgressStyle};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::OsString;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use ureq::http::{HeaderValue, Response, Uri};

use super::adapter::{AdapterConfig, detect_checkpoint_family, sha256_file};
use super::direct::{HEAD_CONFIG, HEAD_WEIGHTS};
use super::downloader::HfRepo;
use super::safetensors::pickle_advice;
use crate::engine::dataset::sha256_hex;
use crate::engine::model_calibration::{MODEL_CALIBRATION_FILENAME, record_calibration_sha256};
use crate::ui::clean;

/// The largest JSON document read into memory: an API answer, a config, or a shard index.
const JSON_LIMIT: u64 = 16 << 20;
const MAX_REDIRECTS: usize = 5;
/// Requests per file or API call. A download that gives up keeps its `.part` file, so running the
/// command again resumes it.
const ATTEMPTS: u32 = 5;
const FIRST_WAIT: Duration = Duration::from_millis(500);
const LONGEST_WAIT: Duration = Duration::from_secs(60);
/// Held while a download writes into a directory. It stays there: deleting it would let two
/// processes each lock a different file.
const LOCK_FILE: &str = ".lemmata.lock";

const INDEX: &str = "model.safetensors.index.json";
const MANIFEST: &str = "training_manifest.json";
/// The questions of a fine-tune, which `lemmata models push` publishes with it.
pub const SCHEMA: &str = "schema.json";
const ADAPTER_WEIGHTS: &str = "adapter_model.safetensors";

/// The files that lemmata or `train.py` reads by name from a checkpoint folder. A plan adds
/// `tokenizer/*`, the shards of an index, and the files that a composite config.json names.
const CHECKPOINT_FILES: [&str; 20] = [
    "config.json",
    "encoder/config.json",
    "rl_agent_config.json",
    "gliclass_config.json",
    "training_manifest.json",
    SCHEMA,
    "MODEL_MANIFEST.json",
    "lemmata_calibration.json",
    "model.safetensors",
    "adapter_config.json",
    ADAPTER_WEIGHTS,
    HEAD_CONFIG,
    HEAD_WEIGHTS,
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "spm.model",
    "vocab.txt",
    "vocab.json",
    "merges.txt",
];

/// The keys of a composite model's config.json (`"decision_format": "vllm-sr-decision"`) that
/// name its files.
const COMPOSITE_KEYS: [&str; 6] = [
    "backbone",
    "decision_weights",
    "model_config",
    "tokenizer",
    "manifest",
    "calibration",
];

/// A client for one Hub endpoint.
#[derive(Debug)]
pub struct Hub {
    agent: ureq::Agent,
    /// `https://huggingface.co` or `HF_ENDPOINT`, with no slash at the end.
    endpoint: String,
    /// `Bearer <token>`, marked sensitive, so `Debug` does not show it.
    auth: Option<HeaderValue>,
    /// Hugging Face caches to reuse weights from. They are only ever read.
    caches: Vec<PathBuf>,
}

/// One commit of a repo, and the files to download from it.
#[derive(Debug, Clone)]
pub struct Plan {
    pub repo: HfRepo,
    /// The folder of the repo that holds the checkpoint, or `""` for its root.
    pub subfolder: String,
    /// The 40-hex commit. Every file comes from it, even if the branch moves meanwhile.
    pub commit: String,
    pub files: Vec<PlanFile>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PlanFile {
    /// Path in the checkpoint folder, and in the target directory.
    pub name: String,
    pub size: u64,
    /// The Hub gives one only for files in LFS storage: weights and large tokenizers.
    pub sha256: Option<String>,
}

impl Plan {
    pub fn total_bytes(&self) -> u64 {
        self.files
            .iter()
            .fold(0, |sum, f| sum.saturating_add(f.size))
    }
}

/// `lemmata_source.json`: where a model directory came from. It is written after every file is in
/// place, so a directory that has it holds a complete download.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceRecord {
    pub schema_version: u32,
    pub repo_id: String,
    /// `""` for the root of the repo.
    #[serde(default)]
    pub subfolder: String,
    /// The 40-hex commit.
    pub revision: String,
    pub downloaded_at_utc: String,
    /// The SHA-256 of each file as it was downloaded.
    pub files: BTreeMap<String, String>,
}

impl SourceRecord {
    pub const FILE: &str = "lemmata_source.json";

    /// The record in `dir`, or `None` when the download is incomplete or was not made by lemmata.
    pub fn load(dir: &Path) -> Option<Self> {
        let raw = std::fs::read(dir.join(Self::FILE)).ok()?;
        let record: Self = serde_json::from_slice(&raw).ok()?;
        // A model's folder can come from anyone, and paths are made from this name.
        let is_safe = record.subfolder.is_empty() || check_name(&record.subfolder).is_ok();
        (record.schema_version == 1 && is_hex(&record.revision, 40) && is_safe).then_some(record)
    }
}

/// One result of [`Hub::search`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SearchHit {
    /// `<org>/<repo>`, valid after `hf:`.
    pub repo_id: String,
    pub pipeline_tag: Option<String>,
    pub downloads: u64,
    pub likes: u64,
    pub tags: Vec<String>,
}

/// What the Hub says about a repo at one commit.
#[derive(Debug, Clone, Serialize)]
pub struct RepoInfo {
    pub repo_id: String,
    pub commit: String,
    pub private: bool,
    /// Its owner asks for an agreement or an approval before a download.
    pub gated: bool,
    pub license: Option<String>,
    pub pipeline_tag: Option<String>,
    pub downloads: u64,
    pub likes: u64,
    pub last_modified: Option<String>,
    pub tags: Vec<String>,
    /// Every file of the repo, with its size.
    pub files: Vec<PlanFile>,
}

/// One file for [`Hub::push`].
#[derive(Debug)]
pub struct Upload {
    /// Path in the repo.
    pub name: String,
    pub content: Content,
    /// Leave the repo's own file of this name as it is. For a generated model card.
    pub keep_theirs: bool,
}

#[derive(Debug)]
pub enum Content {
    File(PathBuf),
    Bytes(Vec<u8>),
}

impl Content {
    pub fn size(&self) -> std::io::Result<u64> {
        match self {
            Self::File(path) => path.metadata().map(|m| m.len()),
            Self::Bytes(bytes) => Ok(bytes.len() as u64),
        }
    }

    /// `len` bytes from byte `from`.
    fn part(&self, from: u64, len: u64) -> std::io::Result<Box<dyn Read + '_>> {
        Ok(match self {
            Self::File(path) => {
                let mut file = File::open(path)?;
                file.seek(SeekFrom::Start(from))?;
                Box::new(file.take(len))
            }
            Self::Bytes(bytes) => Box::new(bytes[from as usize..].take(len)),
        })
    }
}

/// What [`Hub::push`] did.
#[derive(Debug, Clone, Serialize)]
pub struct Pushed {
    pub repo_id: String,
    pub commit: String,
    pub private: bool,
    /// The files in the commit: all of them, except a `keep_theirs` file that the repo had.
    pub files: Vec<String>,
}

#[derive(Deserialize)]
struct ModelInfo {
    sha: String,
    siblings: Vec<Sibling>,
    /// Missing means public, so that a push which must stay private stops.
    #[serde(default)]
    private: bool,
    /// `false`, `"auto"`, or `"manual"`.
    #[serde(default)]
    gated: Value,
    pipeline_tag: Option<String>,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(rename = "lastModified")]
    last_modified: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    /// The YAML header of the repo's README.md.
    #[serde(rename = "cardData", default)]
    card: Value,
}

#[derive(Deserialize)]
struct Sibling {
    rfilename: String,
    size: Option<u64>,
    lfs: Option<Lfs>,
}

#[derive(Deserialize)]
struct Lfs {
    sha256: String,
}

/// A failed request.
enum Fail {
    /// It may work when sent again, after this long if the server said so.
    Retry(anyhow::Error, Option<Duration>),
    Stop(anyhow::Error),
}

impl From<anyhow::Error> for Fail {
    fn from(e: anyhow::Error) -> Self {
        Fail::Stop(e)
    }
}

impl Hub {
    /// The Hub at `HF_ENDPOINT` or huggingface.co, with the user's token when there is one:
    /// `HF_TOKEN`, else `$HF_HOME/token`, else `~/.cache/huggingface/token`.
    pub fn from_env() -> Result<Self> {
        Self::from_env_with(|name| std::env::var_os(name))
    }

    /// `from_env`, with `env` giving the value of an environment variable.
    pub fn from_env_with(env: impl Fn(&str) -> Option<OsString>) -> Result<Self> {
        let var = |name: &str| env(name).filter(|v| !v.is_empty());
        let default_home = var("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| var("HOME").map(|home| Path::new(&home).join(".cache")))
            .map(|cache| cache.join("huggingface"));
        let homes: Vec<PathBuf> = var("HF_HOME")
            .map(PathBuf::from)
            .into_iter()
            .chain(default_home)
            .collect();

        let token = var("HF_TOKEN")
            .and_then(|t| t.into_string().ok())
            .into_iter()
            .chain(
                homes
                    .iter()
                    .filter_map(|home| std::fs::read_to_string(home.join("token")).ok()),
            )
            .map(|t| t.trim().to_string())
            .find(|t| !t.is_empty());
        let auth = token
            .map(|token| {
                let mut header = HeaderValue::from_str(&format!("Bearer {token}")).map_err(|_| {
                    anyhow!("The Hugging Face token has characters that no token has. Set HF_TOKEN again, or run `hf auth login`")
                })?;
                header.set_sensitive(true);
                anyhow::Ok(header)
            })
            .transpose()?;

        let endpoint = match var("HF_ENDPOINT") {
            Some(url) => check_endpoint(&url.to_string_lossy())?,
            None => "https://huggingface.co".to_string(),
        };
        // Redirects are followed in `get`, which decides where the token goes.
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .max_redirects(0)
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .timeout_per_read(Some(Duration::from_secs(60)))
            .timeout_per_write(Some(Duration::from_secs(60)))
            .build()
            .new_agent();
        Ok(Self {
            agent,
            endpoint,
            auth,
            // `lemmata gpu setup` exports HF_HUB_CACHE.
            caches: var("HF_HUB_CACHE")
                .map(PathBuf::from)
                .into_iter()
                .chain(homes.iter().map(|home| home.join("hub")))
                .collect(),
        })
    }

    /// Whether requests carry an access token.
    pub fn has_token(&self) -> bool {
        self.auth.is_some()
    }

    /// Pin `revision` (a branch, tag, or commit) of `repo` to its commit, and pick the files of the
    /// checkpoint in `subfolder` (`""` for the root). Only the API and small JSON files are read.
    ///
    /// Refuses a model that lemmata cannot run, or that has no safetensors weights. `raw` skips
    /// that check and also takes every other data file at the top of the folder, for a model that
    /// something else will load.
    pub fn plan(&self, repo: &HfRepo, revision: &str, subfolder: &str, raw: bool) -> Result<Plan> {
        let subfolder = subfolder.trim_end_matches('/');
        let mut what = repo.to_string();
        if !subfolder.is_empty() {
            check_name(subfolder)?;
            what = format!("{what}/{subfolder}");
        }
        let info = self.model_info(repo, revision)?;
        let listed = list_folder(info.siblings, subfolder).with_context(|| what.clone())?;
        if listed.is_empty() {
            bail!("{repo} has no files in '{subfolder}' at revision '{revision}'");
        }

        let mut plan = Plan {
            repo: repo.clone(),
            subfolder: subfolder.to_string(),
            commit: info.sha,
            files: Vec::new(),
        };
        let read = |name: &str| self.json(&self.file_url(&plan, name), &format!("{what}: {name}"));
        let check = (!raw).then_some(". `lemmata models download --raw` downloads it anyway");
        plan.files = choose(&what, &listed, check, &read)?;
        Ok(plan)
    }

    /// The content of `name`, a small JSON file of `plan`.
    pub fn read_json(&self, plan: &Plan, name: &str) -> Result<Vec<u8>> {
        let what = format!("{}: {name}", plan.repo);
        self.json(&self.file_url(plan, name), &what)
    }

    /// The API's record of `repo` at `revision`, with a size for every file.
    fn model_info(&self, repo: &HfRepo, revision: &str) -> Result<ModelInfo> {
        let url = format!(
            "{}/api/models/{}/revision/{}?blobs=true",
            self.endpoint,
            repo.repo_id(),
            encode(revision)
        );
        let at = format!("{repo} at revision '{revision}'");
        let info: ModelInfo = parse(&at, &self.json(&url, &at)?)?;
        if !is_hex(&info.sha, 40) {
            bail!("{at}: the Hub did not name a commit");
        }
        Ok(info)
    }

    /// What the Hub says about `repo` at `revision` (a branch, tag, or commit). No file is read.
    pub fn info(&self, repo: &HfRepo, revision: &str) -> Result<RepoInfo> {
        let info = self.model_info(repo, revision)?;
        let license = match info.card["license"].as_str() {
            Some("other") => info.card["license_name"].as_str().or(Some("other")),
            license => license,
        };
        Ok(RepoInfo {
            repo_id: repo.repo_id(),
            commit: info.sha,
            private: info.private,
            gated: !matches!(info.gated, Value::Null | Value::Bool(false)),
            license: license.map(clean),
            pipeline_tag: info.pipeline_tag.as_deref().map(clean),
            downloads: info.downloads,
            likes: info.likes,
            last_modified: info.last_modified.as_deref().map(clean),
            tags: info.tags.iter().map(|tag| clean(tag)).collect(),
            files: list_folder(info.siblings, "")?.into_values().collect(),
        })
    }

    /// Download `plan` into `target`, and write its `lemmata_source.json`.
    ///
    /// Files that are already there and verified are kept, and weights in the Hugging Face cache
    /// are reused. After a failure, the same call resumes, and until every file is here and
    /// verified, the version that `target` held stays as it was. Only one process at a time writes
    /// into `target`; others wait, and then find it complete.
    pub fn download(&self, plan: &Plan, target: &Path) -> Result<SourceRecord> {
        let place = std::path::absolute(target)?;
        let nearest = place.ancestors().find_map(|dir| dir.canonicalize().ok());
        for cache in self.caches.iter().filter_map(|c| c.canonicalize().ok()) {
            if nearest.as_ref().is_some_and(|dir| dir.starts_with(&cache)) {
                bail!(
                    "{} is inside the Hugging Face cache, which lemmata never writes to. Choose another directory",
                    place.display()
                );
            }
        }
        install(plan, target, &|file, path, progress| match self
            .reuse_cached(plan, file, path, progress)?
        {
            Some(found) => Ok(found),
            None => self.fetch(plan, file, path, progress),
        })
    }

    /// Models on the Hub that match `query` and carry every tag of `tags`, most downloaded first.
    pub fn search(&self, query: &str, limit: usize, tags: &[&str]) -> Result<Vec<SearchHit>> {
        #[derive(Deserialize)]
        struct Found {
            id: String,
            pipeline_tag: Option<String>,
            #[serde(default)]
            downloads: u64,
            #[serde(default)]
            likes: u64,
            #[serde(default)]
            tags: Vec<String>,
        }
        let mut url = format!(
            "{}/api/models?search={}&limit={limit}&sort=downloads&direction=-1",
            self.endpoint,
            encode(query)
        );
        for tag in tags {
            url.push_str(&format!("&filter={}", encode(tag)));
        }
        let what = "Hugging Face model search";
        let found: Vec<Found> = parse(what, &self.json(&url, what)?)?;
        Ok(found
            .into_iter()
            // Old repos such as `gpt2` have no organization, and `hf:` cannot name them.
            .filter(|f| matches!(HfRepo::parse(&format!("hf:{}", f.id)), Ok(Some(_))))
            .take(limit)
            .map(|f| SearchHit {
                repo_id: f.id,
                pipeline_tag: f.pipeline_tag.as_deref().map(clean),
                downloads: f.downloads,
                likes: f.likes,
                tags: f.tags.iter().map(|t| clean(t)).collect(),
            })
            .collect())
    }

    /// The snapshot of `repo` at `revision` (a branch, tag, or commit) in the user's Hugging Face
    /// cache, and its commit. Sends nothing.
    pub fn cached(&self, repo: &HfRepo, revision: &str) -> Option<(PathBuf, String)> {
        check_name(revision).ok()?;
        self.caches.iter().find_map(|cache| {
            let home = cache.join(format!("models--{}--{}", repo.org, repo.repo));
            let commit = match is_hex(revision, 40) {
                true => revision.to_string(),
                false => std::fs::read_to_string(home.join("refs").join(revision)).ok()?,
            };
            let commit = commit.trim();
            let snapshot = home.join("snapshots").join(commit);
            (is_hex(commit, 40) && snapshot.is_dir()).then(|| (snapshot, commit.to_string()))
        })
    }

    /// Commit `files` to the model repo `repo`, and create it when it does not exist.
    ///
    /// A new repo is private unless `public`. Its visibility is read back before a file is sent, and
    /// a public repo is refused unless `public`. The visibility of a repo that exists never changes,
    /// and no file is deleted: a repo with model files that `files` lacks is refused, because a
    /// loader would mix two models.
    pub fn push(&self, repo: &HfRepo, files: &[Upload], public: bool) -> Result<Pushed> {
        if !self.has_token() {
            bail!(
                "Publishing needs a Hugging Face token with write access. Set HF_TOKEN, or run `hf auth login`"
            );
        }
        let what = "your Hugging Face token";
        let me: Value = parse(
            what,
            &self.json(&format!("{}/api/whoami-v2", self.endpoint), what)?,
        )?;
        if me.pointer("/auth/accessToken/role") == Some(&json!("read")) {
            bail!(
                "Your Hugging Face token can only read. Make one with write access, and set HF_TOKEN to it"
            );
        }

        let api = format!("{}/api/models/{}", self.endpoint, repo.repo_id());
        if !self.is_there(repo, &api)? {
            let new = json!({"name": repo.repo, "organization": repo.org, "type": "model",
                             "visibility": if public { "public" } else { "private" }});
            let url = format!("{}/api/repos/create", self.endpoint);
            self.post(&url, &format!("create {repo}"), "application/json", &new)?;
        }
        let there = self.info(repo, "main")?;
        if !there.private && !public {
            bail!(
                "{repo} is public, so nothing was sent. Pass --public to publish there, or choose another repo"
            );
        }
        let theirs = |name: &str| there.files.iter().any(|f| f.name == name);
        let files: Vec<&Upload> = files
            .iter()
            .filter(|f| !(f.keep_theirs && theirs(&f.name)))
            .collect();
        let of_a_model = |name: &str| {
            CHECKPOINT_FILES.contains(&name) || name.ends_with(".safetensors") || name == INDEX
        };
        let stale = there
            .files
            .iter()
            .find(|old| of_a_model(&old.name) && !files.iter().any(|f| f.name == old.name));
        if let Some(old) = stale {
            bail!(
                "{repo} holds {}, which this push does not have, so the repo would mix two models. Nothing was sent. Add that file, push to another repo, or delete the file on the Hub",
                old.name
            );
        }

        let mut sizes = Vec::new();
        for file in &files {
            check_name(&file.name)?;
            sizes.push(
                file.content
                    .size()
                    .with_context(|| format!("Cannot read {}", file.name))?,
            );
        }
        let in_lfs = self.upload_modes(&api, &files, &sizes)?;
        let mut lines = vec![json!({"key": "header", "value": {
            "summary": format!("Upload with lemmata {}", env!("CARGO_PKG_VERSION")), "description": ""}})];
        let mut large = Vec::new();
        for ((file, &size), in_lfs) in files.iter().zip(&sizes).zip(in_lfs) {
            if in_lfs {
                let oid = match &file.content {
                    Content::File(path) => sha256_file(path)?,
                    Content::Bytes(bytes) => sha256_hex(bytes),
                };
                lines.push(json!({"key": "lfsFile", "value":
                    {"path": file.name, "algo": "sha256", "oid": oid, "size": size}}));
                large.push((*file, size, oid));
            } else {
                let mut bytes = Vec::new();
                file.content.part(0, size)?.read_to_end(&mut bytes)?;
                lines.push(json!({"key": "file", "value":
                    {"content": base64(&bytes), "path": file.name, "encoding": "base64"}}));
            }
        }
        self.upload_large(repo, &large)?;

        // Sent once: when the answer to a commit is lost, a second one would be a duplicate.
        let body: String = lines.iter().map(|line| format!("{line}\n")).collect();
        let what = format!("commit to {repo}");
        let done = self
            .post_once(
                &format!("{api}/commit/main"),
                &what,
                "application/x-ndjson",
                body.as_bytes(),
            )
            .map_err(|(Fail::Stop(e) | Fail::Retry(e, _))| {
                e.context("The commit failed. Run the command again: large files that are there are not sent twice")
            })?;
        let commit = done["commitOid"].as_str().filter(|c| is_hex(c, 40));
        Ok(Pushed {
            repo_id: repo.repo_id(),
            commit: commit
                .with_context(|| format!("{what}: the Hub did not name the commit"))?
                .to_string(),
            private: there.private,
            files: files.iter().map(|f| f.name.clone()).collect(),
        })
    }

    fn is_there(&self, repo: &HfRepo, api: &str) -> Result<bool> {
        let what = repo.to_string();
        retry(&|line| eprintln!("{line}"), || {
            let res = self.get(api, &what, 0)?;
            match res.status().as_u16() {
                200 => Ok(true),
                404 => Ok(false),
                _ => Err(self.refused(&what, &res)),
            }
        })
    }

    /// Whether each file goes to LFS storage, which the Hub decides, or into the commit itself.
    fn upload_modes(&self, api: &str, files: &[&Upload], sizes: &[u64]) -> Result<Vec<bool>> {
        let mut asked = Vec::new();
        for (file, size) in files.iter().zip(sizes) {
            let mut sample = Vec::new();
            file.content.part(0, 512)?.read_to_end(&mut sample)?;
            asked.push(json!({"path": file.name, "sample": base64(&sample), "size": size}));
        }
        let answer = self.post(
            &format!("{api}/preupload/main"),
            "ask how to upload",
            "application/json",
            &json!({"files": asked}),
        )?;
        let modes = answer["files"].as_array().map_or(&[][..], Vec::as_slice);
        files
            .iter()
            .zip(sizes)
            .map(|(file, &size)| {
                let mode = modes.iter().find(|m| m["path"] == file.name.as_str());
                let mode = mode
                    .with_context(|| format!("The Hub does not say how to upload {}", file.name))?;
                if mode["shouldIgnore"] == true {
                    bail!(
                        "The .gitignore of the repo leaves out {}, so the model there would be incomplete",
                        file.name
                    );
                }
                // The commit holds its files in memory, and storage takes no empty file.
                Ok(size > 0 && (mode["uploadMode"] != "regular" || size > 10 << 20))
            })
            .collect()
    }

    /// Send the files that go to LFS storage. The Hub gives a signed URL for each one that it does
    /// not have, and no token goes there.
    fn upload_large(&self, repo: &HfRepo, files: &[(&Upload, u64, String)]) -> Result<()> {
        if files.is_empty() {
            return Ok(());
        }
        const LFS: &str = "application/vnd.git-lfs+json";
        let objects: Vec<Value> = files
            .iter()
            .map(|(_, size, oid)| json!({"oid": oid, "size": size}))
            .collect();
        let url = format!(
            "{}/{}.git/info/lfs/objects/batch",
            self.endpoint,
            repo.repo_id()
        );
        let batch = json!({"operation": "upload", "transfers": ["basic", "multipart"],
                           "objects": objects, "hash_algo": "sha256", "ref": {"name": "main"}});
        let answer = self.post(&url, "ask where to upload", LFS, &batch)?;
        let progress = Progress::new(files.iter().map(|(_, size, _)| size).sum());
        for (file, size, oid) in files {
            let (name, size) = (&file.name, *size);
            let shown = PlanFile {
                name: name.clone(),
                size,
                sha256: None,
            };
            let object = answer["objects"]
                .as_array()
                .and_then(|all| all.iter().find(|o| o["oid"] == oid.as_str()))
                .filter(|o| o["error"].is_null())
                .with_context(|| format!("The Hub does not say where to upload {name}"))?;
            let upload = &object["actions"]["upload"];
            // Without an action, the Hub has the file.
            if !upload.is_null() {
                let to = self.upload_url(name, &upload["href"])?;
                // A number, or a number as text.
                let part_size = match &upload["header"]["chunk_size"] {
                    Value::String(n) => n.parse().ok(),
                    n => n.as_u64(),
                };
                match part_size.filter(|&n| n > 0) {
                    None => {
                        self.put(&to, file, 0, size, &shown, &progress)?;
                    }
                    Some(part_size) => {
                        let mut parts = Vec::new();
                        for n in 1..=size.div_ceil(part_size) {
                            let to = self.upload_url(name, &upload["header"][n.to_string()])?;
                            let from = (n - 1) * part_size;
                            let len = part_size.min(size - from);
                            let etag = self.put(&to, file, from, len, &shown, &progress)?;
                            parts.push(json!({"partNumber": n, "etag": etag}));
                        }
                        self.post(&to, name, LFS, &json!({"oid": oid, "parts": parts}))?;
                    }
                }
                let verify = &object["actions"]["verify"]["href"];
                if !verify.is_null() {
                    let to = self.upload_url(name, verify)?;
                    let body = json!({"oid": oid, "size": size});
                    self.post(&to, name, "application/json", &body)?;
                }
            }
            progress.finish(&shown);
        }
        Ok(())
    }

    /// A URL that the Hub gives for an upload. It must be as safe as a redirect.
    fn upload_url(&self, name: &str, href: &Value) -> Result<String> {
        let endpoint: Uri = self.endpoint.parse().context("HF_ENDPOINT")?;
        href.as_str()
            .and_then(|href| redirect_target(&endpoint, href))
            .map(|url| url.to_string())
            .with_context(|| format!("{name}: the Hub gives no safe URL to upload to"))
    }

    /// PUT `len` bytes of `file` from byte `from`, without the token. Returns the `ETag`.
    fn put(
        &self,
        url: &str,
        file: &Upload,
        from: u64,
        len: u64,
        shown: &PlanFile,
        progress: &Progress,
    ) -> Result<String> {
        retry(&|line| progress.say(line), || {
            let cannot_read = || format!("Cannot read {}", file.name);
            let content = file.content.part(from, len).with_context(cannot_read)?;
            let mut body = Counted {
                content,
                sent: from,
                at: &|sent| progress.at(shown, sent),
            };
            let res = self
                .agent
                .put(url)
                .header("Content-Length", len)
                .send(ureq::SendBody::from_reader(&mut body))
                .map_err(|e| unreachable_server(&file.name, e))?;
            match res.status().as_u16() {
                200..=299 => Ok(header(&res, "etag").to_string()),
                // The storage server never sees the token, so this is not about the user's rights.
                status @ (400..=407 | 409..=428) => Err(Fail::Stop(anyhow!(
                    "{}: the storage server refused it (HTTP {status}). An upload URL works for a limited time, so run the command again",
                    file.name
                ))),
                _ => Err(self.refused(&file.name, &res)),
            }
        })
    }

    /// [`Self::post_once`] with JSON, sent again when that may help.
    fn post(&self, url: &str, what: &str, kind: &str, body: &Value) -> Result<Value> {
        retry(&|line| eprintln!("{line}"), || {
            self.post_once(url, what, kind, body.to_string().as_bytes())
        })
    }

    /// POST `body`, with the token when `url` has the endpoint's own origin. Redirects are refused.
    fn post_once(&self, url: &str, what: &str, kind: &str, body: &[u8]) -> Result<Value, Fail> {
        let endpoint: Uri = self.endpoint.parse().context("HF_ENDPOINT")?;
        let to: Uri = url
            .parse()
            .map_err(|_| anyhow!("{what}: not a valid URL"))?;
        let mut request = self
            .agent
            .post(to.clone())
            .header("Content-Type", kind)
            .header(
                "Accept",
                if kind.contains("lfs") {
                    kind
                } else {
                    "application/json"
                },
            );
        if let Some(auth) = &self.auth
            && origin(&to) == origin(&endpoint)
        {
            request = request.header("Authorization", auth.clone());
        }
        let mut res = request
            .send(body)
            .map_err(|e| unreachable_server(what, e))?;
        match res.status().as_u16() {
            200..=299 => {}
            status @ (401 | 403) => {
                return Err(Fail::Stop(anyhow!(
                    "{what}: the Hub refused your token (HTTP {status}). It needs write access to this repo and its organization"
                )));
            }
            status @ (400 | 409 | 413 | 422) => {
                let said: String = clean(header(&res, "x-error-message"))
                    .chars()
                    .take(300)
                    .collect();
                return Err(Fail::Stop(anyhow!(
                    "{what}: the Hub refused it (HTTP {status}), and says {said:?}"
                )));
            }
            _ => return Err(self.refused(what, &res)),
        }
        let answer = res.body_mut().with_config().limit(JSON_LIMIT).read_to_vec();
        let answer = answer.map_err(|e| unreachable_server(what, e))?;
        // A storage server may answer with no body, or with XML.
        Ok(serde_json::from_slice(&answer).unwrap_or(Value::Null))
    }

    fn file_url(&self, plan: &Plan, name: &str) -> String {
        let path: Vec<String> = plan
            .subfolder
            .split('/')
            .filter(|part| !part.is_empty())
            .chain(name.split('/'))
            .map(encode)
            .collect();
        format!(
            "{}/{}/resolve/{}/{}",
            self.endpoint,
            plan.repo.repo_id(),
            plan.commit,
            path.join("/")
        )
    }

    /// GET a JSON document of at most [`JSON_LIMIT`] bytes.
    fn json(&self, url: &str, what: &str) -> Result<Vec<u8>> {
        let say = |line: &str| eprintln!("{line}");
        retry(&say, || {
            let mut res = self.get(url, what, 0)?;
            if res.status() != 200 {
                return Err(self.refused(what, &res));
            }
            let body = res.body_mut().with_config().limit(JSON_LIMIT);
            body.read_to_vec().map_err(|e| match e {
                ureq::Error::BodyExceedsLimit(_) => Fail::Stop(anyhow!(
                    "{what}: the JSON is larger than {}, the most that lemmata reads",
                    HumanBytes(JSON_LIMIT)
                )),
                e => unreachable_server(what, e),
            })
        })
    }

    /// One GET of `url` from byte `from`, following redirects. The token goes to the endpoint's own
    /// origin only: the Hub redirects every weight file to a CDN, which must not see it.
    fn get(&self, url: &str, what: &str, from: u64) -> Result<Response<ureq::Body>, Fail> {
        let endpoint: Uri = self.endpoint.parse().context("HF_ENDPOINT")?;
        let mut url: Uri = url
            .parse()
            .map_err(|_| anyhow!("{what}: its name does not make a valid URL"))?;
        for _ in 0..=MAX_REDIRECTS {
            let mut request = self.agent.get(url.clone());
            if from > 0 {
                request = request.header("Range", format!("bytes={from}-"));
            }
            if let Some(auth) = &self.auth
                && origin(&url) == origin(&endpoint)
            {
                request = request.header("Authorization", auth.clone());
            }
            let res = request.call().map_err(|e| unreachable_server(what, e))?;
            if !res.status().is_redirection() {
                return Ok(res);
            }
            url = redirect_target(&url, header(&res, "location")).with_context(|| {
                format!("{what}: refused a redirect that is not a plain https URL")
            })?;
        }
        Err(Fail::Stop(anyhow!(
            "{what}: more than {MAX_REDIRECTS} redirects"
        )))
    }

    /// Why the server said no. Its own words are not shown: they are untrusted.
    fn refused(&self, what: &str, res: &Response<ureq::Body>) -> Fail {
        let status = res.status().as_u16();
        let why = match (status, header(res, "x-error-code")) {
            (401 | 403, "GatedRepo") => {
                "the repo is gated. Accept its terms on its page, then set HF_TOKEN to a token of that account"
            }
            (401 | 403, _) if self.has_token() => {
                "the Hub refused your token. The repo is private or does not exist, or the token has expired (check HF_TOKEN, or run `hf auth login`)"
            }
            (401 | 403, _) => {
                "the repo does not exist, or it is private. Check the name, or set HF_TOKEN to a token that can read it"
            }
            (404, "RevisionNotFound") => "the repo has no such revision",
            (404, _) => "not found. Check the name",
            (429, _) if self.has_token() => "rate limited. Wait 5 minutes",
            (429, _) => "rate limited. Set HF_TOKEN for a higher limit, or wait 5 minutes",
            (500..=599, _) => "the server failed",
            _ => "unexpected answer",
        };
        let error = anyhow!("{what}: {why} (HTTP {status})");
        match status {
            408 | 429 | 500..=599 => {
                let after = header(res, "retry-after").parse().ok();
                Fail::Retry(error, after.map(Duration::from_secs))
            }
            _ => Fail::Stop(error),
        }
    }

    /// Stage a copy of a file from a Hugging Face cache next to `path`. Returns its path and
    /// SHA-256.
    ///
    /// Never a hard link: it shares its bytes with the cache, so one write in place would corrupt
    /// every project that uses that cache. lemmata does write in place: `calibrate` and `finetune
    /// merge` write JSON and tokenizer files so, and train.py writes adapters, heads, and merged
    /// weights.
    fn reuse_cached(
        &self,
        plan: &Plan,
        file: &PlanFile,
        path: &Path,
        progress: &Progress,
    ) -> Result<Option<(PathBuf, String)>> {
        let Some(sha256) = &file.sha256 else {
            return Ok(None);
        };
        let repo = format!("models--{}--{}", plan.repo.org, plan.repo.repo);
        let snapshot = Path::new("snapshots")
            .join(&plan.commit)
            .join(&plan.subfolder)
            .join(&file.name);
        // The blob also matches when another commit of the repo holds the same file.
        let blob = Path::new("blobs").join(sha256);
        let cached = self
            .caches
            .iter()
            .flat_map(|cache| [&snapshot, &blob].map(|file| cache.join(&repo).join(file)))
            .find(|p| {
                p.metadata()
                    .is_ok_and(|m| m.is_file() && m.len() == file.size)
            });
        let Some(cached) = cached else {
            return Ok(None);
        };

        // Not `.part`: a resumed download appends to that one.
        let copy = with_suffix(path, ".cached");
        if copy_bytes(&cached, &copy).is_ok() && sha256_file(&copy)? == *sha256 {
            progress.say(&format!("{}: reused from {}", file.name, cached.display()));
            return Ok(Some((copy, sha256.clone())));
        }
        progress.say(&format!(
            "{}: the copy in the Hugging Face cache is damaged or unreadable, so it is downloaded",
            file.name
        ));
        remove_if_there(&copy)?;
        Ok(None)
    }

    /// Download one file to `<path>.part`, and verify it. Returns that path and its SHA-256.
    fn fetch(
        &self,
        plan: &Plan,
        file: &PlanFile,
        path: &Path,
        progress: &Progress,
    ) -> Result<(PathBuf, String)> {
        let url = self.file_url(plan, &file.name);
        let part = with_suffix(path, ".part");
        // Never write through a symlink, and never resume what cannot be verified afterwards.
        if file.sha256.is_none() || !part.symlink_metadata().is_ok_and(|m| m.is_file()) {
            remove_if_there(&part)?;
        }
        loop {
            let resumed = part.metadata().is_ok_and(|m| m.len() > 0);
            retry(&|line| progress.say(line), || {
                self.fetch_once(&url, file, &part, progress)
            })?;
            let sha256 = sha256_file(&part)?;
            if file.sha256.as_ref().is_none_or(|want| *want == sha256) {
                return Ok((part, sha256));
            }
            std::fs::remove_file(&part)?;
            if !resumed {
                bail!(
                    "{}: the download does not match the SHA-256 that the Hub gives, so it was deleted. Run the command again",
                    file.name
                );
            }
            progress.say(&format!(
                "{}: the partial file does not belong to this version, so it was deleted. Starting again",
                file.name
            ));
        }
    }

    /// One attempt to complete `part`. Appends to what is there.
    fn fetch_once(
        &self,
        url: &str,
        file: &PlanFile,
        part: &Path,
        progress: &Progress,
    ) -> Result<(), Fail> {
        let name = &file.name;
        let mut out = OpenOptions::new()
            .create(true)
            .append(true)
            .open(part)
            .with_context(|| format!("Cannot write {}", part.display()))?;
        let mut have = out
            .metadata()
            .context("Cannot read the partial file")?
            .len();
        if file.sha256.is_none() || have > file.size {
            out.set_len(0).context("Cannot empty the partial file")?;
            have = 0;
        }
        if have < file.size {
            let mut res = self.get(url, name, have)?;
            let start = format!("bytes {have}-");
            let total = format!("/{}", file.size);
            let range = header(&res, "content-range");
            match res.status().as_u16() {
                206 if have > 0 && range.starts_with(&start) && range.ends_with(&total) => {}
                // The whole file, from a server that ignores `Range`.
                200 => {
                    out.set_len(0).context("Cannot empty the partial file")?;
                    have = 0;
                }
                206 | 416 => {
                    out.set_len(0).context("Cannot empty the partial file")?;
                    return Err(Fail::Retry(
                        anyhow!("{name}: the server did not continue where the partial file ends"),
                        None,
                    ));
                }
                _ => return Err(self.refused(name, &res)),
            }
            let mut body = res.body_mut().as_reader();
            let mut buffer = vec![0u8; 128 << 10];
            loop {
                let n = match body.read(&mut buffer) {
                    Ok(0) => break,
                    Ok(n) => n,
                    Err(e) => return Err(unreachable_server(name, e.into())),
                };
                if n as u64 > file.size - have {
                    remove_if_there(part)?;
                    return Err(Fail::Stop(anyhow!(
                        "{name}: the server sent more than the {} bytes that the Hub lists, so the download was deleted",
                        file.size
                    )));
                }
                out.write_all(&buffer[..n])
                    .with_context(|| format!("Cannot write {}", part.display()))?;
                have += n as u64;
                progress.at(file, have);
            }
            if have < file.size {
                return Err(Fail::Retry(
                    anyhow!(
                        "{name}: the connection closed after {have} of {} bytes",
                        file.size
                    ),
                    None,
                ));
            }
        }
        // `lemmata_source.json` must not outlive the data in a power failure.
        out.sync_all()
            .with_context(|| format!("Cannot write {}", part.display()))?;
        Ok(())
    }
}

/// The files in `listed` that make up the checkpoint `what`: by name, or because a config or a shard
/// index names them. `read` gives the content of one. With `check`, a model that lemmata cannot run
/// is refused, and the error ends with that text. Without it, every other data file at the top is
/// taken too.
fn choose(
    what: &str,
    listed: &BTreeMap<String, PlanFile>,
    check: Option<&str>,
    read: &dyn Fn(&str) -> Result<Vec<u8>>,
) -> Result<Vec<PlanFile>> {
    let mut names: BTreeSet<String> = listed
        .keys()
        .filter(|name| {
            CHECKPOINT_FILES.contains(&name.as_str())
                || Path::new(name).parent() == Some(Path::new("tokenizer"))
                || check.is_none() && !name.contains('/')
        })
        .filter(|name| fetchable(name) && *name != SourceRecord::FILE)
        .cloned()
        .collect();
    if !names.contains("model.safetensors") && listed.contains_key(INDEX) {
        names.insert(INDEX.to_string());
    }
    // A file that another file names: it must be there, or the model is incomplete.
    let named = |by: &str, name: &str| -> Result<String> {
        check_name(name).with_context(|| format!("{what}: {by}"))?;
        if !fetchable(name) {
            bail!(
                "{what}: {by} names {name}, and lemmata downloads only safetensors weights, JSON, and tokenizer files"
            );
        }
        if !listed.contains_key(name) {
            bail!("{what}: {by} names {name}, which the model does not have, so it is incomplete");
        }
        Ok(name.to_string())
    };

    let config = match listed.contains_key("config.json") {
        true => read("config.json")?,
        false => b"{}".to_vec(),
    };
    let parsed: Value = parse(&format!("{what}: config.json"), &config)?;
    // The authors' own code runs these models, when the user allows it (see `worker`). That code
    // needs the whole repository, and the limits of lemmata's own loaders do not apply.
    let by_worker = super::worker::serves_config(&parsed) || what == super::worker::VEGA_READER;
    if by_worker {
        let all = listed.keys().filter(|name| *name != SourceRecord::FILE);
        names.extend(all.cloned());
    }
    for key in COMPOSITE_KEYS {
        let mut values = Vec::new();
        strings_in(&parsed[key], &mut values);
        // Other models use these keys for values such as "resnet50".
        for name in values.into_iter().filter(|v| known_extension(v)) {
            names.insert(named("config.json", name)?);
        }
    }
    if let Some(hint) = check.filter(|_| !by_worker) {
        check_runnable(what, listed, &names, &config, read, hint)?;
    }

    let indexes: Vec<String> = names
        .iter()
        .filter(|name| name.ends_with(".safetensors.index.json"))
        .cloned()
        .collect();
    for index in indexes {
        let doc: Value = parse(&format!("{what}: {index}"), &read(&index)?)?;
        let shards: Option<BTreeSet<&str>> = doc["weight_map"]
            .as_object()
            .and_then(|map| map.values().map(Value::as_str).collect());
        // Shard names are relative to the index.
        let folder = index.rsplit_once('/').map_or("", |(folder, _)| folder);
        for shard in shards.with_context(|| format!("{what}: {index} has no weight_map"))? {
            let name = match folder {
                "" => shard.to_string(),
                _ => format!("{folder}/{shard}"),
            };
            names.insert(named(&index, &name)?);
        }
    }

    // macOS and Windows would write names that differ only in case to one file.
    let mut seen = HashSet::from([SourceRecord::FILE.to_string()]);
    if let Some(name) = names.iter().find(|n| !seen.insert(n.to_lowercase())) {
        bail!("{what}: the name {name} is taken by another file of the download");
    }
    if names.is_empty() {
        bail!("{what} has no file that lemmata reads (safetensors, JSON, tokenizer files)");
    }
    Ok(names.iter().map(|name| listed[name].clone()).collect())
}

/// Stages one file of a plan beside its path, and returns the staged path and its SHA-256.
type Obtain<'a> = &'a dyn Fn(&PlanFile, &Path, &Progress) -> Result<(PathBuf, String)>;

/// Bring the files of `plan` into `target`, and write its `lemmata_source.json`. See
/// [`Hub::download`].
fn install(plan: &Plan, target: &Path, obtain: Obtain) -> Result<SourceRecord> {
    std::fs::create_dir_all(target)
        .with_context(|| format!("Cannot create {}", target.display()))?;
    let root = target.canonicalize()?;
    let _lock = lock(&root)?;

    let repo_id = plan.repo.repo_id();
    let old = SourceRecord::load(&root);
    let same = old.as_ref().filter(|r| {
        r.repo_id == repo_id && r.subfolder == plan.subfolder && r.revision == plan.commit
    });
    let progress = Progress::new(plan.total_bytes());
    let mut files = same.map(|r| r.files.clone()).unwrap_or_default();
    let mut missing = Vec::new();
    for file in &plan.files {
        let path = local_path(&root, &file.name)?;
        match in_place(file, &path, same, &progress)? {
            Some(sha256) => {
                progress.finish(file);
                files.insert(file.name.clone(), sha256);
            }
            None => missing.push((file, path)),
        }
    }
    if let (Some(same), true) = (same, missing.is_empty()) {
        return Ok(same.clone());
    }

    let mut verified: Vec<(PathBuf, PathBuf, &str)> = Vec::new();
    for (file, path) in missing {
        if let Some(folder) = path.parent() {
            std::fs::create_dir_all(folder)
                .with_context(|| format!("Cannot create {}", folder.display()))?;
        }
        let (part, sha256) = obtain(file, &path, &progress).inspect_err(|_| {
            // The start of a download can go on later. A copy starts again, so it only takes space.
            for (copy, ..) in &verified {
                if copy.extension().is_some_and(|e| e == "cached") {
                    let _ = std::fs::remove_file(copy);
                }
            }
        })?;
        progress.finish(file);
        files.insert(file.name.clone(), sha256);
        verified.push((part, path, &file.name));
    }

    // Files that only the old version had are deleted: a loader would pick a stale
    // model.safetensors over new shards.
    let old_files = old.map(|old| old.files).unwrap_or_default();
    let dropped = old_files.keys().filter(|name| !files.contains_key(*name));
    let dropped: Vec<(PathBuf, &str)> = dropped
        .filter_map(|name| Some((local_path(&root, name).ok()?, name.as_str())))
        .collect();
    let edits = edited(&root, &old_files, &files, &verified, &dropped)?;
    // Without a record, new weights can be here already, from a switch that stopped in the middle.
    let new_weights = old_files.is_empty()
        || verified
            .iter()
            .map(|(.., name)| *name)
            .chain(dropped.iter().map(|(_, name)| *name))
            .any(|name| name.ends_with(".safetensors") && old_files.get(name) != files.get(name));

    // The switch to the new version. There is no record while it is going on, so a crash here
    // shows as an incomplete directory.
    let record_path = root.join(SourceRecord::FILE);
    remove_if_there(&record_path)?;
    let mut kept = None;
    for (path, name) in edits {
        if name == MODEL_CALIBRATION_FILENAME && !new_weights {
            progress.say(&format!(
                "{name}: yours is kept, because the weights did not change"
            ));
            kept = Some(path);
            continue;
        }
        let aside = (1..)
            .map(|n| match n {
                1 => with_suffix(&path, ".before-update"),
                n => with_suffix(&path, &format!(".before-update-{n}")),
            })
            .find(|aside| !aside.exists())
            .expect("a free name");
        rename(&path, &aside)?;
        progress.say(&format!(
            "{name}: not the file that lemmata downloaded, so it is now {}",
            aside.display()
        ));
    }
    for (path, _) in dropped {
        if kept.as_ref() != Some(&path) {
            remove_if_there(&path)?;
        }
    }
    for (part, path, _) in verified {
        match kept.as_ref() == Some(&path) {
            true => remove_if_there(&part)?,
            false => rename(&part, &path)?,
        }
    }
    // The manifest holds the SHA-256 of the calibration, and one of the two can be the user's.
    let is_edited =
        |name: &str| sha256_file(&root.join(name)).is_ok_and(|sha| files.get(name) != Some(&sha));
    if is_edited(MODEL_CALIBRATION_FILENAME) || is_edited(MANIFEST) {
        record_calibration_sha256(&root)?;
    }
    let record = SourceRecord {
        schema_version: 1,
        repo_id,
        subfolder: plan.subfolder.clone(),
        revision: plan.commit.clone(),
        downloaded_at_utc: crate::engine::metrics::format_utc_iso8601(),
        files,
    };
    let part = with_suffix(&record_path, ".part");
    remove_if_there(&part)?;
    let mut out =
        File::create(&part).with_context(|| format!("Cannot write {}", part.display()))?;
    out.write_all(serde_json::to_string_pretty(&record)?.as_bytes())?;
    out.sync_all()?;
    rename(&part, &record_path)?;
    Ok(record)
}

/// The files that an update replaces or deletes and that the user changed: they are neither what
/// was downloaded nor what comes now. Nobody edits weights by hand, so those are not read.
fn edited<'a>(
    root: &Path,
    old: &BTreeMap<String, String>,
    new: &BTreeMap<String, String>,
    verified: &[(PathBuf, PathBuf, &'a str)],
    dropped: &[(PathBuf, &'a str)],
) -> Result<Vec<(PathBuf, &'a str)>> {
    let mine = sha256_file(&root.join(MODEL_CALIBRATION_FILENAME)).ok();
    let mut edits = Vec::new();
    let replaced = verified.iter().map(|(_, path, name)| (path, *name));
    for (path, name) in replaced.chain(dropped.iter().map(|(path, name)| (path, *name))) {
        if name.ends_with(".safetensors") || !path.is_file() {
            continue;
        }
        let mut here = sha256_file(path)?;
        // `calibrate` writes the SHA-256 of its profile into the manifest. That is not an edit.
        if name == MANIFEST
            && let (Some(mine), Some(theirs)) = (&mine, old.get(MODEL_CALIBRATION_FILENAME))
            && let Ok(text) = std::fs::read_to_string(path)
        {
            here = sha256_hex(text.replace(mine.as_str(), theirs).as_bytes());
        }
        if ![old.get(name), new.get(name)].contains(&Some(&here)) {
            edits.push((path.clone(), name));
        }
    }
    Ok(edits)
}

/// Run `attempt` until it works, stops, or has failed [`ATTEMPTS`] times.
fn retry<T>(say: &dyn Fn(&str), mut attempt: impl FnMut() -> Result<T, Fail>) -> Result<T> {
    let mut wait = FIRST_WAIT;
    let mut left = ATTEMPTS;
    loop {
        left -= 1;
        match attempt() {
            Ok(value) => return Ok(value),
            Err(Fail::Stop(e)) => return Err(e),
            Err(Fail::Retry(e, _)) if left == 0 => {
                return Err(e.context(format!(
                    "Gave up after {ATTEMPTS} attempts. Run the command again to continue"
                )));
            }
            Err(Fail::Retry(e, asked)) => {
                let pause = asked.unwrap_or(wait).min(LONGEST_WAIT);
                say(&format!("{e:#}. Trying again in {pause:?}"));
                std::thread::sleep(pause);
                wait *= 2;
            }
        }
    }
}

fn unreachable_server(what: &str, e: ureq::Error) -> Fail {
    let why = match &e {
        // Its message can quote what the server sent.
        ureq::Error::Protocol(_) => "it broke the HTTP protocol".to_string(),
        e => clean(&e.to_string()),
    };
    let error = anyhow!("{what}: cannot read from the server: {why}");
    match e {
        ureq::Error::Io(_)
        | ureq::Error::Timeout(_)
        | ureq::Error::ConnectionFailed
        | ureq::Error::HostNotFound
        | ureq::Error::Protocol(_) => Fail::Retry(error, None),
        _ => Fail::Stop(error),
    }
}

/// Every file below the folder `dir`, by its path in it. File symlinks count, as in a Hugging Face
/// cache, and folder symlinks do not.
pub fn folder_files(dir: &Path) -> Result<BTreeMap<String, PlanFile>> {
    let mut files = BTreeMap::new();
    let mut folders = vec![String::new()];
    while let Some(folder) = folders.pop() {
        let path = dir.join(&folder);
        let entries = std::fs::read_dir(&path).and_then(Iterator::collect::<Result<Vec<_>, _>>);
        for entry in entries.with_context(|| format!("Cannot read {}", path.display()))? {
            let name = format!("{folder}{}", entry.file_name().to_string_lossy());
            if entry.file_type()?.is_dir() {
                folders.push(format!("{name}/"));
            } else if let Ok(meta) = entry.path().metadata()
                && meta.is_file()
            {
                // The Hugging Face cache names the target of a large file by its SHA-256.
                let blob = std::fs::read_link(entry.path()).ok();
                let blob = blob.and_then(|to| Some(to.file_name()?.to_str()?.to_string()));
                let file = PlanFile {
                    name: name.clone(),
                    size: meta.len(),
                    sha256: blob.filter(|name| is_hex(name, 64)),
                };
                files.insert(name, file);
            }
        }
    }
    Ok(files)
}

/// The files of the folder `dir` that [`Hub::plan`] would take from a repo that holds the same ones
/// (`all`, from [`folder_files`]), after the same checks.
pub fn checkpoint_files(dir: &Path, all: &BTreeMap<String, PlanFile>) -> Result<Vec<PlanFile>> {
    choose(&dir.display().to_string(), all, Some(""), &|name| {
        let mut bytes = Vec::new();
        File::open(dir.join(name))
            .and_then(|file| file.take(JSON_LIMIT + 1).read_to_end(&mut bytes))
            .with_context(|| format!("Cannot read {}", dir.join(name).display()))?;
        if bytes.len() as u64 > JSON_LIMIT {
            bail!(
                "{name} is larger than the {} that lemmata reads",
                HumanBytes(JSON_LIMIT)
            );
        }
        Ok(bytes)
    })
}

/// The repo, the folder in it, and the commit that the files in `dir` came from: what lemmata
/// recorded, or the place of `dir` in a Hugging Face cache.
pub fn source_of(dir: &Path) -> Option<(HfRepo, String, String)> {
    let repo = |id: &str| HfRepo::parse(&format!("hf:{id}")).ok().flatten();
    if let Some(record) = SourceRecord::load(dir) {
        return Some((repo(&record.repo_id)?, record.subfolder, record.revision));
    }
    // `models--<org>--<repo>/snapshots/<commit>/<folder>`
    let path = std::path::absolute(dir).ok()?;
    let parts: Vec<&str> = path.iter().filter_map(|part| part.to_str()).collect();
    let (at, id) = parts
        .iter()
        .enumerate()
        .rev()
        .find_map(|(at, part)| Some((at, part.strip_prefix("models--")?)))?;
    let [_, "snapshots", commit, folder @ ..] = &parts[at..] else {
        return None;
    };
    let folder = folder.join("/");
    let is_safe = folder.is_empty() || check_name(&folder).is_ok();
    (is_safe && is_hex(commit, 40)).then_some((
        repo(&id.replacen("--", "/", 1))?,
        folder,
        commit.to_string(),
    ))
}

/// Copy the files of `plan` from the folder `from` into `target`, and write its
/// `lemmata_source.json`. Sends nothing, and only reads `from`. Never a link: lemmata writes into
/// its model directories in place, and `from` belongs to the user or to the Hugging Face cache.
pub fn import(plan: &Plan, from: &Path, target: &Path) -> Result<SourceRecord> {
    super::home::refuse_hf_cache(target)?;
    if !is_hex(&plan.commit, 40) {
        bail!(
            "'{}' is not a commit. Give all 40 characters of the one that the files came from",
            plan.commit
        );
    }
    install(plan, target, &|file, path, progress| {
        let copy = with_suffix(path, ".cached");
        copy_bytes(&from.join(&file.name), &copy)
            .with_context(|| format!("Cannot copy {} to {}", file.name, copy.display()))?;
        let sha256 = sha256_file(&copy)?;
        if file.sha256.as_ref().is_some_and(|want| *want != sha256) {
            remove_if_there(&copy)?;
            progress.bar.finish_and_clear();
            bail!(
                "{} in {} is damaged: it does not have the SHA-256 that was recorded when it was downloaded. Download the model again",
                file.name,
                from.display()
            );
        }
        Ok((copy, sha256))
    })
}

/// Not `std::fs::copy`, which copies the permissions too: `hf` keeps its cache read-only.
fn copy_bytes(from: &Path, to: &Path) -> std::io::Result<()> {
    if let Err(e) = std::fs::remove_file(to)
        && e.kind() != ErrorKind::NotFound
    {
        return Err(e);
    }
    let mut out = File::create(to)?;
    std::io::copy(&mut File::open(from)?, &mut out)?;
    out.sync_all()
}

/// A body that reports how far it is read.
struct Counted<'a> {
    content: Box<dyn Read + 'a>,
    sent: u64,
    at: &'a dyn Fn(u64),
}

impl Read for Counted<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let n = self.content.read(buffer)?;
        self.sent += n as u64;
        (self.at)(self.sent);
        Ok(n)
    }
}

/// Refuse a checkpoint that lemmata cannot run while only its small configs are here.
fn check_runnable(
    what: &str,
    listed: &BTreeMap<String, PlanFile>,
    names: &BTreeSet<String>,
    config: &[u8],
    read: &dyn Fn(&str) -> Result<Vec<u8>>,
    hint: &str,
) -> Result<()> {
    let has = |name: &str| names.contains(name);
    let base = names.iter().any(|name| {
        (name.ends_with(".safetensors") || name.ends_with(".safetensors.index.json"))
            && name != ADAPTER_WEIGHTS
            && name != HEAD_WEIGHTS
    });
    if !base && !(has("adapter_config.json") && has(ADAPTER_WEIGHTS)) {
        let folders: BTreeSet<&str> = listed
            .keys()
            .filter(|name| name.ends_with(".safetensors"))
            .filter_map(|name| Some(name.rsplit_once('/')?.0))
            .collect();
        let Some(first) = folders.first() else {
            bail!(
                "{what} has no safetensors weights (it may hold only PyTorch .bin files). {}",
                pickle_advice("lemmata models download")
            );
        };
        // Only a folder on this computer comes without a hint.
        let advice = match hint {
            "" => format!("Import one of them, such as {what}/{first}"),
            _ => "Name one with `lemmata models download --subfolder <folder>`".into(),
        };
        let folders: Vec<&str> = folders.iter().copied().collect();
        bail!(
            "{what} has no weights at its top, but in these folders: {}. {advice}",
            folders.join(", ")
        );
    }
    if has(HEAD_CONFIG) && !has(HEAD_WEIGHTS) {
        bail!("{what} has {HEAD_CONFIG} but no {HEAD_WEIGHTS}, so its upload is incomplete");
    }

    // The loaders' own checks decide. They read a directory, and the target may hold another
    // version, so the configs go to a new private one.
    static PLANS: AtomicUsize = AtomicUsize::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let dir = std::env::temp_dir().join(format!(
        "lemmata-hub-{}-{}-{nanos}",
        std::process::id(),
        PLANS.fetch_add(1, Ordering::Relaxed)
    ));
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder
        .create(&dir)
        .with_context(|| format!("Cannot create {}", dir.display()))?;
    let checked = (|| -> Result<()> {
        std::fs::create_dir(dir.join("encoder"))?;
        for name in [
            "config.json",
            "encoder/config.json",
            "rl_agent_config.json",
            "gliclass_config.json",
            "training_manifest.json",
            HEAD_CONFIG,
            "adapter_config.json",
        ] {
            if has(name) {
                let bytes = match name {
                    "config.json" => config.to_vec(),
                    _ => read(name)?,
                };
                std::fs::write(dir.join(name), bytes)?;
            }
        }
        if base {
            detect_checkpoint_family(&dir)?;
        } else {
            AdapterConfig::load(&dir)?;
        }
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    checked.map_err(|e| {
        // The message names the temporary directory, and may quote the config.
        let why = format!("{e:#}").replace(&*dir.to_string_lossy(), what);
        anyhow!("lemmata cannot run this model: {}{hint}", clean(&why))
    })?;
    if base && !names.iter().any(|name| name.ends_with("tokenizer.json")) {
        let advice = match hint {
            "" => "",
            _ => {
                ". `lemmata models download --raw` gets the other files, and then `lemmata models inspect` names the command that makes it"
            }
        };
        bail!("{what} has no tokenizer.json, and lemmata needs that file{advice}");
    }
    Ok(())
}

/// The files in `folder` of a repo, by their path in it.
fn list_folder(siblings: Vec<Sibling>, folder: &str) -> Result<BTreeMap<String, PlanFile>> {
    let mut files = BTreeMap::new();
    for sibling in siblings {
        // One unsafe name means a broken or hostile server, so nothing of this repo is used.
        check_name(&sibling.rfilename)?;
        let name = match folder {
            "" => Some(sibling.rfilename.as_str()),
            _ => sibling
                .rfilename
                .strip_prefix(folder)
                .and_then(|rest| rest.strip_prefix('/')),
        };
        let Some(name) = name.map(str::to_string) else {
            continue;
        };
        let size = sibling
            .size
            .with_context(|| format!("the Hub gives no size for {name}"))?;
        let sha256 = sibling.lfs.map(|lfs| lfs.sha256.to_ascii_lowercase());
        if sha256.as_ref().is_some_and(|sha| !is_hex(sha, 64)) {
            bail!("the Hub gives a SHA-256 for {name} that is not one");
        }
        let file = PlanFile {
            name: name.clone(),
            size,
            sha256,
        };
        if files.insert(name.clone(), file).is_some() {
            bail!("the Hub lists {name} twice");
        }
    }
    Ok(files)
}

/// A name from the network becomes a path below the target directory and is printed, so it must be
/// a plain relative path: not absolute, no `..`, no backslash, no empty part, no control character.
fn check_name(name: &str) -> Result<()> {
    let plain = name
        .split('/')
        .all(|part| !matches!(part, "" | "." | "..") && !part.contains('\\'))
        && !name.contains(char::is_control)
        // `C:x` on Windows.
        && Path::new(name)
            .components()
            .all(|part| matches!(part, Component::Normal(_)));
    if !plain {
        bail!("refused the unsafe file name {name:?}");
    }
    Ok(())
}

/// Where `name` goes below `root`. An existing folder on the way must be a real one: a symlink
/// would lead out of `root`.
fn local_path(root: &Path, name: &str) -> Result<PathBuf> {
    check_name(name)?;
    let path = root.join(name);
    for folder in path.ancestors().skip(1).take_while(|dir| *dir != root) {
        if folder.symlink_metadata().is_ok_and(|m| !m.is_dir()) {
            bail!(
                "{} is a symlink or a file, and lemmata writes only into real folders of a model directory. Remove it",
                folder.display()
            );
        }
    }
    Ok(path)
}

/// The SHA-256 of a file that needs no download, or `None`.
fn in_place(
    file: &PlanFile,
    path: &Path,
    same: Option<&SourceRecord>,
    progress: &Progress,
) -> Result<Option<String>> {
    let Ok(meta) = path.metadata() else {
        return Ok(None);
    };
    match &file.sha256 {
        Some(sha256) => {
            let good = meta.len() == file.size && sha256_file(path)? == *sha256;
            Ok(good.then(|| sha256.clone()))
        }
        // The Hub gives no hash for a small file, so the record of this same commit decides. A file
        // that was edited since (a temperature, for example) is the user's: keep it.
        None => {
            let Some(recorded) = same.and_then(|r| r.files.get(&file.name)) else {
                return Ok(None);
            };
            if *recorded != sha256_file(path)? {
                progress.say(&format!(
                    "{}: changed since it was downloaded, so it is kept. Delete it to download it again",
                    file.name
                ));
                return Ok(Some(recorded.clone()));
            }
            // An import records what its folder held, which can be a file of another commit.
            Ok((meta.len() == file.size).then(|| recorded.clone()))
        }
    }
}

/// Wait until this process alone writes into `root`. The lock ends when the file is dropped, or
/// with the process.
fn lock(root: &Path) -> Result<File> {
    let path = root.join(LOCK_FILE);
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("Cannot write {}", path.display()))?;
    let locked = match file.try_lock() {
        Err(TryLockError::WouldBlock) => {
            eprintln!("Waiting for another download into {}", root.display());
            file.lock()
        }
        Err(TryLockError::Error(e)) => Err(e),
        Ok(()) => Ok(()),
    };
    locked.with_context(|| {
        format!(
            "Cannot lock {}. Download to a local disk, and copy the model from there",
            path.display()
        )
    })?;
    Ok(file)
}

/// A bar over the whole download on a terminal, and a plain line now and then elsewhere.
struct Progress {
    bar: ProgressBar,
    /// Bytes of the files before the current one.
    done: Cell<u64>,
    spoke: Cell<Instant>,
}

impl Progress {
    fn new(total: u64) -> Self {
        let style =
            "{bar:30} {binary_bytes}/{binary_total_bytes} {binary_bytes_per_sec} {eta} {msg}";
        Self {
            bar: ProgressBar::new(total)
                .with_style(ProgressStyle::with_template(style).expect("a valid template"))
                .with_finish(ProgressFinish::AndClear),
            done: Cell::new(0),
            spoke: Cell::new(Instant::now()),
        }
    }

    /// Print a line above the bar, or a plain line.
    fn say(&self, line: &str) {
        self.bar.suspend(|| eprintln!("{line}"));
        self.spoke.set(Instant::now());
    }

    fn at(&self, file: &PlanFile, have: u64) {
        self.bar.set_message(file.name.clone());
        self.bar.set_position(self.done.get().saturating_add(have));
        if self.bar.is_hidden() && self.spoke.get().elapsed() > Duration::from_secs(10) {
            let (have, size) = (HumanBytes(have), HumanBytes(file.size));
            self.say(&format!("{}: {have} of {size}", file.name));
        }
    }

    fn finish(&self, file: &PlanFile) {
        self.done.set(self.done.get().saturating_add(file.size));
        self.bar.set_position(self.done.get());
        self.say(&format!("{}: {} ok", file.name, HumanBytes(file.size)));
    }
}

/// `HF_ENDPOINT`, checked as `--teacher` checks its base URL. The error does not show the value,
/// which may hold a password.
fn check_endpoint(raw: &str) -> Result<String> {
    let url = raw.trim().trim_end_matches('/');
    let web = url.parse::<Uri>().is_ok_and(|uri| {
        matches!(uri.scheme_str(), Some("http" | "https"))
            && uri.host().is_some_and(|h| !h.is_empty())
    });
    if !web || url.contains(['@', '?', '#']) {
        bail!(
            "HF_ENDPOINT must be http(s)://host[:port][/path], with no user, password, query, or fragment"
        );
    }
    Ok(url.to_string())
}

fn origin(url: &Uri) -> (Option<&str>, Option<String>, Option<u16>) {
    let port = match url.scheme_str() {
        Some("https") => 443,
        _ => 80,
    };
    (
        url.scheme_str(),
        url.host().map(str::to_ascii_lowercase),
        url.port_u16().or(Some(port)),
    )
}

/// The absolute URL of a `Location` header (the Hub sends relative ones for small files), or `None`
/// for one that is not a web URL, carries a user, or leaves https.
fn redirect_target(from: &Uri, location: &str) -> Option<Uri> {
    let scheme = from.scheme_str()?;
    let next: Uri = if location.starts_with("//") {
        format!("{scheme}:{location}").parse().ok()?
    } else if location.starts_with('/') {
        format!("{scheme}://{}{location}", from.authority()?)
            .parse()
            .ok()?
    } else {
        location.parse().ok()?
    };
    let secure = match next.scheme_str()? {
        "https" => true,
        "http" => scheme == "http",
        _ => false,
    };
    (secure && !next.authority()?.as_str().contains('@')).then_some(next)
}

/// A response header, or `""`.
fn header<'a>(res: &'a Response<ureq::Body>, name: &str) -> &'a str {
    res.headers()
        .get(name)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("")
}

/// Parse JSON from the network. The error gives the place, not the text there.
fn parse<T: DeserializeOwned>(what: &str, bytes: &[u8]) -> Result<T> {
    serde_json::from_slice(bytes).map_err(|e| {
        anyhow!(
            "{what}: not the JSON that lemmata expects (line {}, column {})",
            e.line(),
            e.column()
        )
    })
}

/// Every string value below `value`.
fn strings_in<'a>(value: &'a Value, found: &mut Vec<&'a str>) {
    match value {
        Value::String(text) => found.push(text),
        Value::Array(items) => items.iter().for_each(|item| strings_in(item, found)),
        Value::Object(map) => map.values().for_each(|item| strings_in(item, found)),
        _ => {}
    }
}

fn known_extension(name: &str) -> bool {
    matches!(
        name.rsplit_once('.'),
        Some((_, "safetensors" | "json" | "jinja" | "txt" | "model"))
    )
}

/// The kinds of file that lemmata downloads: data, never code (`.py`) or pickles (`.bin`), and
/// nothing from the folders where model cards keep their pictures and results.
fn fetchable(name: &str) -> bool {
    let mut folders = name.split('/').rev().skip(1);
    known_extension(name) && !folders.any(|f| matches!(f, "assets" | "eval"))
}

fn is_hex(text: &str, len: usize) -> bool {
    text.len() == len && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Percent-encode one part of a URL path, or a query value.
fn encode(text: &str) -> String {
    let mut out = String::new();
    for b in text.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn base64(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let byte = |i: usize| u32::from(*group.get(i).unwrap_or(&0));
        let bits = byte(0) << 16 | byte(1) << 8 | byte(2);
        for digit in 0..4 {
            out.push(match digit <= group.len() {
                true => DIGITS[(bits >> (18 - 6 * digit) & 63) as usize] as char,
                false => '=',
            });
        }
    }
    out
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

fn rename(from: &Path, to: &Path) -> Result<()> {
    std::fs::rename(from, to)
        .with_context(|| format!("Cannot move {} to {}", from.display(), to.display()))
}

fn remove_if_there(path: &Path) -> Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != ErrorKind::NotFound => {
            Err(e).with_context(|| format!("Cannot delete {}", path.display()))
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redirects_stay_on_https_and_never_carry_a_user() {
        let from: Uri = "https://hub.example:8443/org/model/resolve/x"
            .parse()
            .unwrap();
        let to = |location: &str| redirect_target(&from, location).map(|url| url.to_string());
        let some = |url: &str| Some(url.to_string());
        assert_eq!(to("/api/x?y=1"), some("https://hub.example:8443/api/x?y=1"));
        assert_eq!(to("//cdn.example/x"), some("https://cdn.example/x"));
        assert_eq!(to("https://cdn.example/x"), some("https://cdn.example/x"));
        for refused in [
            "http://cdn.example/x",
            "https://user:pass@cdn.example/x",
            "file:///etc/passwd",
            "relative/x",
            "",
        ] {
            assert_eq!(to(refused), None, "{refused}");
        }
    }

    #[test]
    fn an_origin_is_the_scheme_the_host_and_the_port() {
        let same = |a: &str, b: &str| origin(&a.parse().unwrap()) == origin(&b.parse().unwrap());
        assert!(same("https://hub.example/a", "https://HUB.example:443/b"));
        assert!(!same("https://hub.example", "http://hub.example"));
        assert!(!same("https://hub.example", "https://hub.example:8443"));
        assert!(!same("https://hub.example", "https://hub.example.evil"));
    }
}
