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
//! What the network sends is untrusted. File names, sizes, and redirects are checked here, text
//! from a server is not shown as it came, and the access token goes to the endpoint's own
//! origin only.

use anyhow::{Context, Result, anyhow, bail};
use indicatif::{HumanBytes, ProgressBar, ProgressFinish, ProgressStyle};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::OsString;
use std::fs::{File, OpenOptions, TryLockError};
use std::io::{ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use ureq::http::{HeaderValue, Response, Uri};

use super::adapter::{AdapterConfig, detect_checkpoint_family, sha256_file};
use super::direct::{HEAD_CONFIG, HEAD_WEIGHTS};
use super::downloader::HfRepo;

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
const ADAPTER_WEIGHTS: &str = "adapter_model.safetensors";

/// The files that lemmata or `train.py` reads by name from a checkpoint folder. A plan adds
/// `tokenizer/*`, the shards of an index, and the files that a composite config.json names.
const CHECKPOINT_FILES: [&str; 19] = [
    "config.json",
    "encoder/config.json",
    "rl_agent_config.json",
    "gliclass_config.json",
    "training_manifest.json",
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
        (record.schema_version == 1 && is_hex(&record.revision, 40)).then_some(record)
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

#[derive(Deserialize)]
struct ModelInfo {
    sha: String,
    siblings: Vec<Sibling>,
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

        let mut names: BTreeSet<String> = listed
            .keys()
            .filter(|name| {
                CHECKPOINT_FILES.contains(&name.as_str())
                    || Path::new(name).parent() == Some(Path::new("tokenizer"))
                    || raw && !name.contains('/')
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
                bail!(
                    "{what}: {by} names {name}, which the repo does not have, so its upload is incomplete"
                );
            }
            Ok(name.to_string())
        };

        let config = match listed.contains_key("config.json") {
            true => read("config.json")?,
            false => b"{}".to_vec(),
        };
        let parsed: Value = parse(&format!("{what}: config.json"), &config)?;
        for key in COMPOSITE_KEYS {
            let mut values = Vec::new();
            strings_in(&parsed[key], &mut values);
            // Other models use these keys for values such as "resnet50".
            for name in values.into_iter().filter(|v| known_extension(v)) {
                names.insert(named("config.json", name)?);
            }
        }
        if !raw {
            check_runnable(&what, &names, &config, &read)?;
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
        plan.files = names.iter().map(|name| listed[name].clone()).collect();
        if plan.files.is_empty() {
            bail!("{what} has no file that lemmata downloads (safetensors, JSON, tokenizer files)");
        }
        Ok(plan)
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

        let mut verified = Vec::new();
        for (file, path) in missing {
            if let Some(folder) = path.parent() {
                std::fs::create_dir_all(folder)
                    .with_context(|| format!("Cannot create {}", folder.display()))?;
            }
            let (part, sha256) = match self.reuse_cached(plan, file, &path, &progress)? {
                Some(found) => found,
                None => self.fetch(plan, file, &path, &progress)?,
            };
            progress.finish(file);
            files.insert(file.name.clone(), sha256);
            verified.push((part, path));
        }

        // The switch to the new version. There is no record while it is going on, so a crash here
        // shows as an incomplete directory. Files that only the old version had are deleted: a
        // loader would pick a stale model.safetensors over new shards.
        let record_path = root.join(SourceRecord::FILE);
        remove_if_there(&record_path)?;
        for name in old.iter().flat_map(|old| old.files.keys()) {
            if !files.contains_key(name)
                && let Ok(path) = local_path(&root, name)
            {
                remove_if_there(&path)?;
            }
        }
        for (part, path) in verified {
            rename(&part, &path)?;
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
                pipeline_tag: f.pipeline_tag.as_deref().map(printable),
                downloads: f.downloads,
                likes: f.likes,
                tags: f.tags.iter().map(|t| printable(t)).collect(),
            })
            .collect())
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

    /// Stage a file from a Hugging Face cache next to `path`. Returns its path and SHA-256.
    ///
    /// A hard link costs no space or time, but it shares its bytes with the cache, so a later write
    /// in place would corrupt every project that uses that cache. Only base weights are linked:
    /// lemmata replaces those by renaming a new file over them. The rest is copied, because
    /// `calibrate` and `finetune merge` write JSON and tokenizer files in place, and train.py
    /// writes adapter and head weights so.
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
            // A snapshot is a symlink to its blob, and a hard link to a symlink is no copy of it.
            .filter_map(|link| link.canonicalize().ok())
            .find(|p| {
                p.metadata()
                    .is_ok_and(|m| m.is_file() && m.len() == file.size)
            });
        let Some(cached) = cached else {
            return Ok(None);
        };

        // Not `.part`: a resumed download appends to that one.
        let copy = with_suffix(path, ".cached");
        remove_if_there(&copy)?;
        let base_weights = file.name.ends_with(".safetensors")
            && !file.name.ends_with(ADAPTER_WEIGHTS)
            && !file.name.ends_with(HEAD_WEIGHTS);
        let copied = || -> std::io::Result<()> {
            std::fs::copy(&cached, &copy)?;
            File::open(&copy)?.sync_all()
        };
        let linked = base_weights && std::fs::hard_link(&cached, &copy).is_ok();
        if (linked || copied().is_ok()) && sha256_file(&copy)? == *sha256 {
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
        e => printable(&e.to_string()),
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

/// Refuse a checkpoint that lemmata cannot run while only its small configs are here.
fn check_runnable(
    what: &str,
    names: &BTreeSet<String>,
    config: &[u8],
    read: &dyn Fn(&str) -> Result<Vec<u8>>,
) -> Result<()> {
    let has = |name: &str| names.contains(name);
    let base = names.iter().any(|name| {
        (name.ends_with(".safetensors") || name.ends_with(".safetensors.index.json"))
            && name != ADAPTER_WEIGHTS
            && name != HEAD_WEIGHTS
    });
    if !base && !(has("adapter_config.json") && has(ADAPTER_WEIGHTS)) {
        bail!(
            "{what} has no safetensors weights (it may hold only PyTorch .bin files, or its checkpoint may be in a subfolder). lemmata loads only safetensors"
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
        anyhow!(
            "lemmata cannot run this model: {}. `--raw` downloads it anyway",
            printable(&why)
        )
    })?;
    if base && !names.iter().any(|name| name.ends_with("tokenizer.json")) {
        bail!("{what} has no tokenizer.json, and lemmata needs a fast tokenizer file");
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
            let recorded = same.and_then(|r| r.files.get(&file.name)).cloned();
            if recorded.is_some() && recorded != Some(sha256_file(path)?) {
                progress.say(&format!(
                    "{}: changed since it was downloaded, so it is kept. Delete it to download it again",
                    file.name
                ));
            }
            Ok(recorded)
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

/// Text from the network that is safe to print: a terminal acts on control characters.
fn printable(text: &str) -> String {
    text.chars().filter(|c| !c.is_control()).collect()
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
