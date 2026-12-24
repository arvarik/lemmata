use anyhow::{Context, Result, bail};
use indicatif::HumanBytes;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::SystemTime;

use super::checkpoint::Checkpoint;
use super::direct::HEAD_WEIGHTS;
use super::home;
use super::hub::{Hub, Plan, SourceRecord};
use super::safetensors::pickle_advice;
use crate::finetune::external::{BaseFacts, Trainer, choose_trainer};

/// A Hugging Face model repo named on the command line as `hf:<org>/<repo>`. A model home keeps
/// its download in `hf/<org>--<repo>`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfRepo {
    pub org: String,
    pub repo: String,
}

impl HfRepo {
    /// `Ok(None)` when `spec` is not an `hf:` spec, and an error when it is one but its names
    /// are not a safe `<org>/<repo>`: they become a directory, so `..`, extra slashes, and
    /// characters Hugging Face does not allow are refused.
    pub fn parse(spec: &str) -> Result<Option<Self>> {
        let spec = spec.trim();
        if !spec.get(..3).is_some_and(|p| p.eq_ignore_ascii_case("hf:")) {
            return Ok(None);
        }
        // Hugging Face's own rules: these characters, no `--` or `..`, at most 96 of them, and
        // no `-` or `.` at either end. They also keep `<org>--<repo>` unambiguous.
        let name_ok = |s: &str| {
            let edge = |c: char| c.is_ascii_alphanumeric() || c == '_';
            s.len() <= 96
                && s.chars().all(|c| edge(c) || c == '-' || c == '.')
                && s.starts_with(edge)
                && s.ends_with(edge)
                && !s.contains("--")
                && !s.contains("..")
        };
        match spec[3..].split_once('/') {
            Some((org, repo)) if name_ok(org) && name_ok(repo) => Ok(Some(Self {
                org: org.to_string(),
                repo: repo.to_string(),
            })),
            _ => bail!(
                "Invalid model spec '{spec}': expected hf:<org>/<repo>, two names of letters, digits, '-', '_' and '.' that start and end with a letter, digit or '_' and hold no '--' or '..'"
            ),
        }
    }

    /// `<org>/<repo>`, as the Hub names it.
    pub fn repo_id(&self) -> String {
        format!("{}/{}", self.org, self.repo)
    }

    /// Where a model home keeps the download: `hf/<org>--<repo>`.
    pub fn local_subdir(&self) -> String {
        format!("hf/{}--{}", self.org, self.repo)
    }

    /// The directory of the download, or where a new one goes (see [`home::checkpoint_dir`]).
    pub fn local_dir(&self) -> PathBuf {
        home::checkpoint_dir(&self.local_subdir())
    }

    /// Check that `dir` holds what lemmata's native loaders read from this repo: config.json (in
    /// Laya's layout rl_agent_config.json and encoder/config.json), tokenizer.json, and one
    /// model.safetensors.
    pub fn verify_download(&self, dir: &Path) -> Result<()> {
        let is_laya = ["rl_agent_config.json", "encoder/config.json"]
            .iter()
            .all(|name| dir.join(name).exists());
        if !dir.join("config.json").exists() && !is_laya {
            bail!(
                "{self} is not in {} (no config.json). Run `lemmata models download {self}`.{}",
                dir.display(),
                home::passed_over_hint(&self.local_subdir())
            );
        }
        if super::worker::serves(dir) {
            // Its authors' code reads the other files, and the worker checks them by their record.
            let missing = super::worker::missing_files(dir);
            if !missing.is_empty() {
                bail!(
                    "{self} in {} has no {}. Run `lemmata models download {self}`.",
                    dir.display(),
                    missing.join(", ")
                );
            }
            return Ok(());
        }
        if !dir.join("model.safetensors").exists() {
            if dir.join("model.safetensors.index.json").exists() {
                bail!(self.sharded());
            }
            bail!(
                "{self} has no model.safetensors. {}",
                pickle_advice(&format!("lemmata models download {self}"))
            );
        }
        if !dir.join("tokenizer.json").exists() && !dir.join("tokenizer/tokenizer.json").exists() {
            bail!(
                "{self} has no tokenizer.json in {dir}, and lemmata's native loaders need that file. If the repo has another tokenizer file, such as vocab.txt, transformers converts it: `uv run --no-project --with transformers python -c \"from transformers import AutoTokenizer; AutoTokenizer.from_pretrained('{repo}').save_pretrained('{dir}')\"`.",
                dir = dir.display(),
                repo = self.repo_id()
            );
        }
        Ok(())
    }

    /// Check the download in `dir`, and say how to use it.
    pub fn ready(&self, dir: &Path) -> Result<String> {
        let at = dir.display();
        if dir.join("adapter_config.json").exists() && !dir.join("model.safetensors").exists() {
            return Ok(format!(
                "{self} is ready in {at}. It is an adapter: use it with `--adapter {at}`."
            ));
        }
        if self.to_string() == super::worker::VEGA_READER {
            let home = self.local_dir();
            return Ok(match dir == home {
                true => format!("{self} is ready in {at}. vega-U reads its input with it."),
                false => format!(
                    "{self} is ready in {at}. vega-U reads its input with a copy in {}, and not with this one.",
                    home.display()
                ),
            });
        }
        if super::worker::serves(dir) {
            self.verify_download(dir)?;
            let name = match dir == self.local_dir() {
                true => self.to_string(),
                false => at.to_string(),
            };
            return Ok(format!(
                "{self} is ready in {at}. Only the Python code of its authors can run it. Read that code, and if you trust it, use the model with `-c {name} --trust-remote-code`."
            ));
        }
        if let Ok(base) = BaseFacts::read(dir)
            && let Ok(trainer) = choose_trainer(&base, None)
            && trainer != Trainer::TrainPy
        {
            return Ok(format!(
                "{self} is ready in {at} for `lemmata finetune run -c {self}`, which trains it with {}. The GPU host downloads its weights. lemmata cannot run this model yet.",
                trainer.name()
            ));
        }
        self.verify_download(dir)?;
        let family = super::adapter::detect_checkpoint_family(dir)?;
        // A directory outside the model home has no other name than its path.
        let built_in = Checkpoint::downloadable_checkpoints()
            .iter()
            .find(|c| c.repo_id() == self.repo_id() && c.local_dir() == dir);
        let name = match built_in {
            Some(checkpoint) => checkpoint.short_name().to_string(),
            None if dir == self.local_dir() => self.to_string(),
            None => at.to_string(),
        };
        let mut text = format!(
            "{self} is ready in {at} ({}). Use it with `-c {name}`.",
            super::adapter::config_model_type(dir)
                .unwrap_or_else(|| family.model_type().to_string())
        );
        if super::adapter::is_base_encoder(dir) {
            text.push_str(&format!(
                "\n   It is a base encoder without a task head: fine-tune it with `lemmata finetune run -c {self} --split-dir <splits> --schema <schema.json>`, then pass `--adapter <run>/artifacts`."
            ));
        }
        Ok(text)
    }

    fn sharded(&self) -> String {
        format!(
            "{self} ships sharded safetensors (model-0000N-of-0000M.safetensors), and lemmata's native loaders read one model.safetensors. Save the model as a single file (transformers: `save_pretrained(dir, max_shard_size=\"100GB\")`) and pass that directory with -c."
        )
    }
}

impl std::fmt::Display for HfRepo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "hf:{}/{}", self.org, self.repo)
    }
}

/// Download the checkpoint in `subfolder` (`""` for the root) of `repo` at `revision` (a branch,
/// tag, or commit) into `dir`, and return what it holds. `raw` also takes a model that lemmata
/// cannot run. `dry_run` only plans. Nothing goes to stdout: the caller's output may be JSON.
pub fn download(
    repo: &HfRepo,
    revision: &str,
    subfolder: &str,
    raw: bool,
    dir: &Path,
    dry_run: bool,
) -> Result<Plan> {
    // `Hub::download` knows the caches that exist, and this one knows them by their layout.
    home::refuse_hf_cache(dir)?;
    let hub = Hub::from_env()?;
    let plan = hub.plan(repo, revision, subfolder, raw).and_then(|plan| {
        if !raw {
            refuse_shards(&plan)?;
        }
        Ok(plan)
    });
    let plan = match plan {
        Err(e) if !raw && subfolder.is_empty() => {
            let training = training_plan(&hub, repo, revision);
            training.ok().flatten().ok_or(e)?
        }
        plan => plan?,
    };
    refuse_other_model(dir, &plan)?;
    if dry_run {
        return Ok(plan);
    }
    eprintln!(
        "📥 {repo} at commit {:.12}: {} files, {}, into {}",
        plan.commit,
        plan.files.len(),
        HumanBytes(plan.total_bytes()),
        dir.display()
    );
    let before = weights_written(dir);
    hub.download(&plan, dir)?;
    warn_of_new_weights(dir, &before);
    Ok(plan)
}

/// What `finetune` reads of a base that another trainer than `train.py` trains: all but the
/// weights, which the GPU host downloads itself. `None` for every other model.
fn training_plan(hub: &Hub, repo: &HfRepo, revision: &str) -> Result<Option<Plan>> {
    let mut plan = hub.plan(repo, revision, "", true)?;
    let read = |name: &str| {
        if !plan.files.iter().any(|f| f.name == name) {
            bail!("{repo} has no {name}");
        }
        Ok(serde_json::from_slice(&hub.read_json(&plan, name)?)?)
    };
    let base = BaseFacts::from_files(read, || None)?;
    if choose_trainer(&base, None)? == Trainer::TrainPy {
        return Ok(None);
    }
    plan.files.retain(|f| !f.name.ends_with(".safetensors"));
    Ok(Some(plan))
}

/// When each weights file in `dir` was written. A download keeps the ones that did not change.
fn weights_written(dir: &Path) -> Vec<SystemTime> {
    [
        "model.safetensors",
        "adapter_model.safetensors",
        HEAD_WEIGHTS,
    ]
    .iter()
    .filter_map(|name| dir.join(name).metadata().ok()?.modified().ok())
    .collect()
}

fn warn_of_new_weights(dir: &Path, before: &[SystemTime]) {
    if !before.is_empty() && weights_written(dir) != before {
        eprintln!(
            "⚠️  {} has new weights. Temperatures, probes, OOD profiles, defer policies, and ensembles that were fitted on the old ones do not fit them. Fit them again (for temperatures: `lemmata calibrate --persist-to-model`).",
            dir.display()
        );
    }
}

/// lemmata cannot load shards, so say so before gigabytes are here.
pub fn refuse_shards(plan: &Plan) -> Result<()> {
    let index = |name: &str| name.ends_with(".safetensors.index.json");
    // Only a model that a Python worker runs comes with Python files, and that worker loads shards.
    let by_worker = plan.repo.to_string() == super::worker::VEGA_READER
        || plan.files.iter().any(|f| f.name.ends_with(".py"));
    if !by_worker && plan.files.iter().any(|f| index(&f.name)) {
        bail!(
            "{} `lemmata models download --raw` fetches the shards as they are.",
            plan.repo.sharded()
        );
    }
    Ok(())
}

/// A directory holds one checkpoint: a second one would delete the files of the first.
pub fn refuse_other_model(dir: &Path, plan: &Plan) -> Result<()> {
    let name = |repo: &str, folder: &str| match folder {
        "" => repo.to_string(),
        _ => format!("{repo}/{folder}"),
    };
    let new = name(&plan.repo.repo_id(), &plan.subfolder);
    if let Some(old) = SourceRecord::load(dir).map(|old| name(&old.repo_id, &old.subfolder))
        && !old.eq_ignore_ascii_case(&new)
    {
        bail!(
            "{} already holds {old}, so {new} needs another directory: pass --target-dir, or delete that one",
            dir.display()
        );
    }
    Ok(())
}

/// What lemmata's native loaders read from a Hugging Face repo. The CLI fetches the ones the
/// repo has; the index file only tells sharded weights apart from missing ones. A Laya checkpoint
/// keeps its encoder config and tokenizer in `encoder/` and `tokenizer/`.
const HF_FILES: [&str; 12] = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "rl_agent_config.json",
    "encoder/config.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    // T-Decision-1's prompt template and answer codes, for `finetune`.
    "chat_template.jinja",
    "new256-profile.json",
];

/// How lemmata runs the Hugging Face CLI: `hf`, else `huggingface-cli`, else
/// `uvx --from huggingface_hub hf`, which needs no global install.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfCli {
    /// The program, then the arguments that come before the subcommand.
    pub argv: Vec<String>,
}

impl HfCli {
    /// The first Hugging Face CLI that runs from `PATH`.
    pub fn detect() -> Result<Self> {
        Self::detect_with(|probe| {
            Command::new(probe[0])
                .args(&probe[1..])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
        })
    }

    /// `detect`, with `runs` saying whether a probe command succeeds.
    pub fn detect_with(runs: impl Fn(&[&str]) -> bool) -> Result<Self> {
        // uvx fetches huggingface_hub on first use, so the probe only checks that uvx runs.
        let candidates: [(&[&str], &[&str]); 3] = [
            (&["hf", "--help"], &["hf"]),
            (&["huggingface-cli", "--help"], &["huggingface-cli"]),
            (
                &["uvx", "--version"],
                &["uvx", "--from", "huggingface_hub", "hf"],
            ),
        ];
        match candidates.into_iter().find(|(probe, _)| runs(probe)) {
            Some((_, argv)) => Ok(Self {
                argv: argv.iter().map(|a| a.to_string()).collect(),
            }),
            None => bail!(
                "No Hugging Face CLI found: neither `hf`, `huggingface-cli`, nor `uvx` is in PATH.\n\
                 Install uv (lemmata then runs `uvx --from huggingface_hub hf`):\n\
                   curl -LsSf https://astral.sh/uv/install.sh | sh\n\
                 or the CLI itself:\n\
                   pip install -U huggingface_hub"
            ),
        }
    }

    /// A CLI that is assumed to be installed, such as `hf`.
    pub fn named(bin: &str) -> Self {
        Self {
            argv: vec![bin.to_string()],
        }
    }

    /// A `Command` that runs the CLI, ready for a subcommand.
    pub fn command(&self) -> Command {
        let mut cmd = Command::new(&self.argv[0]);
        cmd.args(&self.argv[1..]);
        cmd
    }

    /// The subcommand that logs in. `hf` keeps it under `auth`, and `huggingface-cli` does not.
    fn login(&self) -> &'static str {
        match self.argv.last().is_some_and(|a| a == "huggingface-cli") {
            true => "login",
            false => "auth login",
        }
    }
}

impl std::fmt::Display for HfCli {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.argv.join(" "))
    }
}

/// `target_dir`, or without one the directory that `checkpoint` has in a model home.
fn dir_for(checkpoint: Checkpoint, target_dir: Option<&Path>) -> PathBuf {
    target_dir.map_or_else(|| checkpoint.local_dir(), Path::to_path_buf)
}

impl Checkpoint {
    /// The repos to download for this checkpoint, each with its directory: `route` has two. A
    /// built-in checkpoint is at the root of a repo of its own.
    pub fn downloads(self, target_dir: Option<&Path>) -> Vec<(HfRepo, PathBuf)> {
        if self == Self::AutoRoute {
            let [english, multilingual] = route_dirs(target_dir);
            let parts = [(Self::English, english), (Self::Multilingual, multilingual)];
            let repos = parts.iter().flat_map(|(c, dir)| c.downloads(Some(dir)));
            return repos.collect();
        }
        let (org, repo) = self.repo_id().split_once('/').expect("<org>/<repo>");
        let (org, repo) = (org.to_string(), repo.to_string());
        vec![(HfRepo { org, repo }, dir_for(self, target_dir))]
    }
}

/// Where `english` and `multilingual` are, the two checkpoints of `route`.
fn route_dirs(target_dir: Option<&Path>) -> [PathBuf; 2] {
    match target_dir {
        None => [Checkpoint::English, Checkpoint::Multilingual].map(|c| c.local_dir()),
        Some(dir) => [dir.to_path_buf(), dir.join("multilingual")],
    }
}

/// Make `dir` ready for a download with the Hugging Face CLI. Its cache is refused, and the
/// record of a download by [`super::hub::Hub`] is deleted: it would name the wrong commit
/// afterwards.
fn prepare_cli_target(dir: &Path) -> Result<()> {
    home::refuse_hf_cache(dir)?;
    std::fs::create_dir_all(dir)
        .with_context(|| format!("Failed to create directory: {}", dir.display()))?;
    // The repo of `english` also holds the folders of the other Laya checkpoints.
    for ckpt in Checkpoint::laya_checkpoints() {
        super::adapter::unlink(&dir.join(ckpt.local_subdir()).join(SourceRecord::FILE))?;
    }
    Ok(())
}

pub struct Downloader {
    pub cli: HfCli,
}

impl Downloader {
    /// Use the first Hugging Face CLI that runs (see [`HfCli::detect`]).
    pub fn detect() -> Result<Self> {
        Ok(Self {
            cli: HfCli::detect()?,
        })
    }

    /// Download a System 1 checkpoint into `target_dir`, or into its own directory.
    pub fn download(
        &self,
        checkpoint: Checkpoint,
        target_dir: Option<&Path>,
        dry_run: bool,
    ) -> Result<()> {
        if checkpoint == Checkpoint::AutoRoute {
            println!(
                "⚡ `route` dispatches across English + Multilingual Laya checkpoints; downloading both..."
            );
            let [en_dir, multi_dir] = route_dirs(target_dir);
            self.download(Checkpoint::English, Some(&en_dir), dry_run)?;
            return self.download(Checkpoint::Multilingual, Some(&multi_dir), dry_run);
        }

        let effective_dir = dir_for(checkpoint, target_dir);
        let repo_id = checkpoint.repo_id();
        let target_str = effective_dir.display().to_string();

        println!("⚡ System 1 Checkpoint: {}", repo_id);
        println!("   Backbone:        {}", checkpoint.backbone());
        println!("   Parameters:      {}", checkpoint.param_count());
        println!("   Context Window:  {} tokens", checkpoint.context_window());
        println!("   Destination:     {}", target_str);

        let token = Hub::from_env().is_ok_and(|hub| hub.has_token());
        println!(
            "   HF Auth:         {}",
            match token {
                true => "Token found",
                false => "No token found (public download)",
            }
        );

        if dry_run {
            println!("\n[DRY RUN] Would execute command:");
            println!(
                "   {} download {} --local-dir {} --exclude \"onnx/*\" --exclude \"*.bin\"",
                self.cli, repo_id, target_str
            );
            return Ok(());
        }

        let before = weights_written(&effective_dir);
        prepare_cli_target(&effective_dir)?;
        println!("\n📥 Downloading model files via {}...", self.cli);
        let mut cmd = self.cli.command();
        cmd.args([
            "download",
            repo_id,
            "--local-dir",
            &target_str,
            "--exclude",
            "onnx/*",
            "--exclude",
            "*.bin",
            "--exclude",
            "img/*",
            "--exclude",
            "*.jpeg",
        ]);

        let status = cmd
            .status()
            .with_context(|| format!("Failed to execute {} download", self.cli))?;

        if !status.success() {
            bail!(
                "Download failed with exit code {:?}. Verify network connection and permissions.",
                status.code()
            );
        }

        let report = self.verify_checkpoint(checkpoint, Some(&effective_dir))?;
        if !report.is_valid {
            bail!(
                "Verification failed after download in {}; missing required files: {:?}",
                report.path.display(),
                report.missing
            );
        }
        println!(
            "✅ Download and verification complete: {}",
            report.path.display()
        );
        warn_of_new_weights(&effective_dir, &before);
        Ok(())
    }

    /// Download what the native loaders read from `hf` (the files in `HF_FILES`) into `dir`, then check
    /// that the repo had a single `model.safetensors` and a backbone lemmata runs.
    pub fn download_hf(&self, hf: &HfRepo, dir: &Path, dry_run: bool) -> Result<()> {
        let mut cmd = self.cli.command();
        // Two or more file names make the CLI skip the ones the repo does not have.
        cmd.arg("download")
            .arg(hf.repo_id())
            .args(HF_FILES)
            .arg("--local-dir")
            .arg(dir);
        let shown = format!(
            "{} download {} {} --local-dir {}",
            self.cli,
            hf.repo_id(),
            HF_FILES.join(" "),
            dir.display()
        );
        if dry_run {
            println!("[DRY RUN] Would execute command:\n   {shown}");
            return Ok(());
        }
        let before = weights_written(dir);
        prepare_cli_target(dir)?;
        println!("📥 Downloading {hf} into {}...\n   {shown}", dir.display());
        let status = cmd
            .status()
            .with_context(|| format!("Failed to execute {} download", self.cli))?;
        if !status.success() {
            bail!(
                "`{shown}` failed with exit code {:?}. Check the repo name and your network; a gated repo needs `{} {}`.",
                status.code(),
                self.cli,
                self.cli.login()
            );
        }
        println!("✅ {}", hf.ready(dir)?);
        warn_of_new_weights(dir, &before);
        Ok(())
    }

    /// Verify that essential model files are present for a specific checkpoint under `target_dir`,
    /// or in its own directory.
    pub fn verify_checkpoint(
        &self,
        checkpoint: Checkpoint,
        target_dir: Option<&Path>,
    ) -> Result<VerificationReport> {
        if checkpoint == Checkpoint::AutoRoute {
            let [en_dir, multi_dir] = route_dirs(target_dir);
            let mut en_rep = self.verify(&en_dir)?;
            let multi_rep = self.verify(&multi_dir)?;
            for (f, sz) in multi_rep.found {
                en_rep.found.push((format!("multilingual/{f}"), sz));
            }
            for m in multi_rep.missing {
                en_rep.missing.push(format!("multilingual/{m}"));
            }
            en_rep.is_valid = en_rep.missing.is_empty();
            return Ok(en_rep);
        }
        let Some(target_dir) = target_dir else {
            return self.verify(&checkpoint.local_dir());
        };
        let sub = checkpoint.local_subdir();
        if !sub.is_empty() && !target_dir.ends_with(sub) {
            let candidate = target_dir.join(sub);
            if candidate.exists() {
                return self.verify(&candidate);
            }
        }
        self.verify(target_dir)
    }

    /// Verify that essential model files (Laya or standard Hugging Face Safetensors layout) are
    /// present in `target_dir` itself: a subfolder holds another checkpoint.
    pub fn verify(&self, target_dir: &Path) -> Result<VerificationReport> {
        let is_laya_layout = target_dir.join("rl_agent_config.json").exists()
            || target_dir.join("encoder/config.json").exists();

        let required_files: &[&str] = if is_laya_layout {
            &[
                "rl_agent_config.json",
                "model.safetensors",
                "tokenizer/tokenizer.json",
                "encoder/config.json",
            ]
        } else {
            &["config.json", "model.safetensors", "tokenizer.json"]
        };

        let mut found = Vec::new();
        let mut missing = Vec::new();

        for &rel in required_files {
            let p = target_dir.join(rel);
            if p.exists() {
                let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                found.push((rel.to_string(), size));
            } else {
                missing.push(rel.to_string());
            }
        }

        let is_valid = missing.is_empty();
        Ok(VerificationReport {
            path: target_dir.to_path_buf(),
            is_valid,
            found,
            missing,
        })
    }
}

pub struct VerificationReport {
    pub path: PathBuf,
    pub is_valid: bool,
    pub found: Vec<(String, u64)>,
    pub missing: Vec<String>,
}

#[cfg(test)]
mod hf_repo_tests {
    use super::{Checkpoint, HfRepo, Path};

    #[test]
    fn every_built_in_checkpoint_names_a_repo() {
        let dir = Path::new("models/laya");
        for &c in Checkpoint::downloadable_checkpoints() {
            let repo = HfRepo::parse(&format!("hf:{}", c.repo_id())).unwrap();
            assert_eq!(c.downloads(Some(dir)), [(repo.unwrap(), dir.to_path_buf())]);
        }
        let [english, multilingual] = &Checkpoint::AutoRoute.downloads(Some(dir))[..] else {
            panic!("route is two checkpoints");
        };
        assert_eq!(*english, Checkpoint::English.downloads(Some(dir))[0]);
        assert_eq!(
            *multilingual,
            Checkpoint::Multilingual.downloads(Some(&dir.join("multilingual")))[0]
        );
    }

    #[test]
    fn hf_specs_name_a_repo_and_its_download_dir() {
        let hf = HfRepo::parse("hf:jhu-clsp/ettin-encoder-17m")
            .unwrap()
            .unwrap();
        assert_eq!(hf.repo_id(), "jhu-clsp/ettin-encoder-17m");
        assert_eq!(hf.to_string(), "hf:jhu-clsp/ettin-encoder-17m");
        assert_eq!(hf.local_subdir(), "hf/jhu-clsp--ettin-encoder-17m");
        assert!(hf.local_dir().ends_with(hf.local_subdir()));
        let upper = HfRepo::parse(" HF:answerdotai/ModernBERT-base ").unwrap();
        assert_eq!(upper.unwrap().repo_id(), "answerdotai/ModernBERT-base");
        for not_hf in ["english", "models/hf/a--b", "runs/x/artifacts", ""] {
            assert!(HfRepo::parse(not_hf).unwrap().is_none(), "{not_hf}");
        }
    }

    // The names become a directory of the model home, so nothing may climb out of it, and
    // `<org>--<repo>` must name one repo only (Hugging Face forbids `--` and `..` too).
    #[test]
    fn hf_specs_that_are_not_one_safe_org_and_repo_are_rejected() {
        for bad in [
            "hf:",
            "hf:org",
            "hf:org/",
            "hf:/repo",
            "hf:a/b/c",
            "hf:../repo",
            "hf:org/..",
            "hf:org/.hidden",
            "hf:org/repo.",
            "hf:-org/repo",
            "hf:a--b/c",
            "hf:a/b..c",
            "hf:org/re po",
            "hf:org/re\\po",
            "hf:org/répo",
        ] {
            let err = HfRepo::parse(bad).unwrap_err().to_string();
            assert!(err.contains("hf:<org>/<repo>"), "{bad}: {err}");
        }
        assert!(HfRepo::parse(&format!("hf:org/{}", "r".repeat(97))).is_err());
    }

    #[test]
    fn an_hf_download_needs_config_tokenizer_and_one_model_safetensors() {
        let dir = std::env::temp_dir().join(format!("lemmata_hf_verify_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let hf = HfRepo::parse("hf:acme/enc").unwrap().unwrap();
        let check = || hf.verify_download(&dir).map_err(|e| e.to_string());
        assert!(
            check()
                .unwrap_err()
                .contains("Run `lemmata models download hf:acme/enc`")
        );
        for f in ["config.json", "tokenizer.json"] {
            std::fs::write(dir.join(f), "{}").unwrap();
        }
        let err = check().unwrap_err();
        assert!(
            err.contains("no model.safetensors")
                && err.contains("`lemmata models download hf:acme/enc --revision refs/pr/"),
            "{err}"
        );
        std::fs::write(dir.join("model.safetensors.index.json"), "{}").unwrap();
        assert!(check().unwrap_err().contains("sharded"));
        std::fs::write(dir.join("model.safetensors"), b"weights").unwrap();
        check().unwrap();
        std::fs::remove_file(dir.join("tokenizer.json")).unwrap();
        assert!(check().unwrap_err().contains("tokenizer.json"));
        // A Laya checkpoint keeps its tokenizer in tokenizer/, and lemmata fetches that layout.
        std::fs::create_dir_all(dir.join("tokenizer")).unwrap();
        std::fs::write(dir.join("tokenizer/tokenizer.json"), "{}").unwrap();
        check().unwrap();
        for f in [
            "rl_agent_config.json",
            "encoder/config.json",
            "tokenizer/tokenizer.json",
            "tokenizer/tokenizer_config.json",
        ] {
            assert!(super::HF_FILES.contains(&f), "{f}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod hf_cli_tests {
    use super::HfCli;

    fn found(installed: &[&str]) -> anyhow::Result<HfCli> {
        HfCli::detect_with(|probe| installed.contains(&probe[0]))
    }

    #[test]
    fn hf_cli_prefers_hf_then_huggingface_cli_then_uvx() {
        let argv = |cli: HfCli| cli.argv;
        assert_eq!(
            argv(found(&["hf", "huggingface-cli", "uvx"]).unwrap()),
            ["hf"]
        );
        assert_eq!(
            argv(found(&["huggingface-cli", "uvx"]).unwrap()),
            ["huggingface-cli"]
        );
        let uvx = found(&["uvx"]).unwrap();
        assert_eq!(uvx.argv, ["uvx", "--from", "huggingface_hub", "hf"]);
        assert_eq!(uvx.to_string(), "uvx --from huggingface_hub hf");
        let cmd = uvx.command();
        assert_eq!(cmd.get_program(), "uvx");
        assert_eq!(cmd.get_args().count(), 3);
        let err = found(&[]).unwrap_err().to_string();
        assert!(err.contains("astral.sh/uv/install.sh"), "{err}");
        // `huggingface-cli` refuses `auth login`.
        let login = |cli: &str| found(&[cli]).unwrap().login();
        assert_eq!(login("hf"), "auth login");
        assert_eq!(login("uvx"), "auth login");
        assert_eq!(login("huggingface-cli"), "login");
    }
}
