//! A `finetune run` as a job for a provider: what the worker gets, and what comes back.

use std::fs::{File, TryLockError};
use std::path::Path;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

use super::watch::explain;
use super::{
    JobHardwareSpec, JobOutcome, JobState, ModelKind, RemoteJobSpec, RunRequest, Secret,
    free_artifacts_dir,
};
use crate::cli::FinetuneRunArgs;
use crate::engine::dataset::sha256_hex;
use crate::finetune::external::{ExternalRun, finish_external};
use crate::finetune::{self, CudaBackend, PrepareOptions, PrepareReport, RunOutcome};
use crate::model::inspect_safetensors;

/// A fine-tune that trains on another machine. Its bundle is written, and nothing is launched yet:
/// give `request` to [`run_jobs`](super::run_jobs), and the job's outcome to [`RemoteRun::outcome`].
#[derive(Debug)]
pub struct RemoteRun {
    pub request: RunRequest,
    pub bundle: PrepareReport,
    prepare: PrepareOptions,
    /// Keeps other processes out of `--out` while this value lives.
    _lock: DirLock,
}

/// Writes the bundle of a `finetune run` into its `--out`, and describes the job that trains it.
/// Refuses the flags that mean something only on this host.
pub fn remote_run(run: &FinetuneRunArgs, max_len: Option<u32>) -> Result<RemoteRun> {
    let trainer = &run.prepare.trainer;
    for (given, flag, why) in [
        (run.cpu, "--cpu", "the rented machine has a GPU"),
        (
            run.prepare.trust_remote_code,
            "--trust-remote-code",
            "every program on the rented machine can reach the files of your other jobs",
        ),
        (
            run.on_checkpoint_cmd.is_some(),
            "--on-checkpoint-cmd",
            "the worker itself stores each checkpoint in the bucket",
        ),
        (
            run.s3_backup.is_some(),
            "--s3-backup",
            "the provider's bucket already gets the checkpoints and the artifacts",
        ),
        (
            trainer.metrics_out.is_some(),
            "--metrics-out",
            "the metrics come back in artifacts/training_manifest.json",
        ),
        (
            trainer.tensorboard.is_some(),
            "--tensorboard",
            "the metrics come back in artifacts/metrics_history.jsonl",
        ),
        (
            trainer.wandb.is_some(),
            "--wandb",
            "WANDB_API_KEY never leaves this machine",
        ),
    ] {
        if given {
            bail!("{flag} does not work with --provider: {why}.");
        }
    }
    let cuda = match run.prepare.cuda.as_deref() {
        Some(wheels) => wheels.parse()?,
        None => CudaBackend::Cu126,
    };
    if cuda == CudaBackend::Cpu {
        bail!("--cuda cpu does not work with --provider: the rented machine has a GPU.");
    }
    // `run_jobs` finds an earlier launch of this run by itself, and the worker then adds the flag.
    let mut train_args = finetune::train_args(run);
    train_args.retain(|a| a != "--resume");
    let device = train_args.windows(2).find(|w| w[0] == "--device");
    if let Some([_, device]) = device.filter(|w| w[1] != "cuda") {
        bail!(
            "--device {device} does not work with --provider: the rented machine has an NVIDIA GPU."
        );
    }
    let hf_token = match run.remote.on.send_hf_token {
        true => Some(
            Secret::from_env("HF_TOKEN")
                .context("--send-hf-token sends the variable HF_TOKEN, and it is not set")?,
        ),
        false => None,
    };
    // Both before the bundle, which replaces the one that is there.
    let lock = lock_dir(&run.prepare.out)?;
    free_artifacts_dir(&run.prepare.out)?;

    let (prepare, bundle) = finetune::write_bundle(&run.prepare, cuda, max_len, true)?;
    let request = RunRequest {
        fingerprint: fingerprint(&bundle, &train_args)?,
        spec: RemoteJobSpec {
            name: bundle.run_id.clone(),
            bundle_tar: bundle
                .tar_path
                .clone()
                .context("The bundle has no archive")?,
            train_args,
            hardware: hardware(run, &prepare, &bundle)?,
            hf_token,
            resume_from: Vec::new(),
        },
        out_dir: bundle.out_dir.clone(),
    };
    Ok(RemoteRun {
        request,
        bundle,
        prepare,
        _lock: lock,
    })
}

#[derive(Debug)]
pub struct DirLock(File);

impl Drop for DirLock {
    fn drop(&mut self) {
        // A child that another thread is just starting has a copy of the file, which keeps the lock.
        let _ = self.0.unlock();
    }
}

/// Lets only one process train or attach into `out`: a second one would race on `remote_job.json`,
/// `artifacts/`, or start a second machine for the same run.
pub fn lock_dir(out: &Path) -> Result<DirLock> {
    std::fs::create_dir_all(out).with_context(|| format!("Cannot create {}", out.display()))?;
    let path = out.join(".lock");
    let file = File::create(&path).with_context(|| format!("Cannot write {}", path.display()))?;
    match file.try_lock() {
        Ok(()) => Ok(DirLock(file)),
        Err(TryLockError::WouldBlock) => bail!(
            "Another lemmata process trains into {}. Let it end, or give this run another --out.",
            out.display()
        ),
        Err(TryLockError::Error(e)) => {
            Err(e).with_context(|| format!("Cannot lock {}", path.display()))
        }
    }
}

/// What the job needs. A bundle for another trainer names its machine itself.
fn hardware(
    run: &FinetuneRunArgs,
    prep: &PrepareOptions,
    bundle: &PrepareReport,
) -> Result<JobHardwareSpec> {
    let dir = &bundle.bundle_dir;
    let dataset_bytes = std::fs::metadata(dir.join("data/train.jsonl"))
        .map(|m| m.len())
        .ok();
    let dataset_rows = Some(bundle.train_rows);
    let estimated_tokens = dataset_bytes.map(|b| (b / 4).max(bundle.train_rows as u64));
    let instance_type = run.remote.on.instance_type.clone();
    let path = dir.join("external.json");
    if !path.exists() {
        return Ok(JobHardwareSpec {
            kind: ModelKind::Encoder,
            params_billion: params_billion(prep),
            qlora: false,
            expected_minutes: None,
            instance_type,
            dataset_bytes,
            dataset_rows,
            estimated_tokens,
        });
    }
    finetune::check_external_run(run)?;
    let text = std::fs::read(&path).with_context(|| format!("Cannot read {}", path.display()))?;
    let external: ExternalRun = serde_json::from_slice(&text)?;
    let instance_type = instance_type.or(external.instance);
    if instance_type.is_none() {
        bail!(
            "lemmata does not know which machine your --trainer-cmd needs. Name one with --instance-type, such as g6e.xlarge."
        );
    }
    Ok(JobHardwareSpec {
        kind: ModelKind::Decision,
        params_billion: None,
        qlora: run.prepare.qlora,
        expected_minutes: None,
        instance_type,
        dataset_bytes,
        dataset_rows,
        estimated_tokens,
    })
}

/// A hash of all that decides the result. As `bundle_sha256` in train.py does, it leaves out what
/// only describes the host that wrote the bundle: another laptop can take the job over.
fn fingerprint(bundle: &PrepareReport, train_args: &[String]) -> Result<String> {
    let path = bundle.bundle_dir.join("bundle_manifest.json");
    let text = std::fs::read(&path).with_context(|| format!("Cannot read {}", path.display()))?;
    let mut manifest: Value = serde_json::from_slice(&text)?;
    manifest["created_by_lemmata_version"] = Value::Null;
    manifest["base_model"]["local_base_header_sha256"] = Value::Null;
    let all = finetune::canonical_json_string(&json!([manifest, train_args]))?;
    Ok(sha256_hex(all.as_bytes()))
}

/// The size of the base: from its weights if they are here, else what lemmata knows of it.
fn params_billion(prep: &PrepareOptions) -> Option<f64> {
    let weights = prep.model.base_weights_dir().join("model.safetensors");
    if let Ok(report) = inspect_safetensors(&weights) {
        return Some(report.total_parameters as f64 / 1e9);
    }
    let millions = prep.model.family.param_count().strip_suffix('M')?;
    Some(millions.parse::<f64>().ok()? / 1e3)
}

impl RemoteRun {
    pub fn prepare_options(&self) -> &PrepareOptions {
        &self.prepare
    }

    /// What [`finetune::run`] returns for a training on this host: verified artifacts, or that it
    /// stopped and can go on. Every other end is an error.
    pub fn outcome(&self, end: &JobOutcome) -> Result<RunOutcome> {
        let why = end.error.as_deref().map(explain);
        let why = why.unwrap_or("no reason is known");
        match (end.state, end.job_ids.last()) {
            (JobState::Completed, _) => {
                let dir = &self.request.out_dir;
                if dir.join("bundle/external.json").exists() {
                    for warning in finish_external(dir)? {
                        println!("⚠️  {warning}");
                    }
                }
                finetune::verify_run(&self.prepare)
            }
            (JobState::Interrupted, _) => Ok(RunOutcome::Interrupted {
                checkpoints: self.request.out_dir.clone(),
            }),
            (JobState::Refused, Some(_)) => bail!(
                "{} was stopped, and not launched again. {why}\nThe same command goes on from its last checkpoint.",
                end.name
            ),
            (_, None) => bail!("{} was not launched. {why}", end.name),
            (_, Some(job)) => bail!(
                "{} has no model: {why}\nIts log: lemmata provider aws logs {job}",
                end.name
            ),
        }
    }
}
