//! What runs on the instance: the user data and the worker script, rendered from templates.
//!
//! The user data stays small: the time limit, the EXIT trap, and the download of the worker script,
//! which must have the SHA-256 that the user data names. Every value that a job brings is checked
//! here against a strict character set and goes into a quoted here-document, never into code.

use anyhow::{Result, bail};
use std::fmt::Write;

const BOOT_SH: &str = include_str!("boot.sh");
const WORKER_SH: &str = include_str!("worker.sh");

/// EC2 refuses longer user data (measured before its base64 encoding).
const MAX_USER_DATA: usize = 16 * 1024;

/// How many parts of the artifacts archive the worker may store.
pub(super) const MAX_ARTIFACT_PARTS: u32 = 8;

/// How many parts of a resumable checkpoint archive the worker may store (up to 40,000 MiB with
/// `--no-role` signed URLs, or unbounded single-stream multipart via `aws s3 cp` with an IAM role).
pub(super) const MAX_CHECKPOINT_PARTS: u32 = 8;

/// The longest time limit, which is also the longest life of a signed URL.
const MAX_HOURS: f64 = 7.0 * 24.0;

/// Options that the worker sets, that name a place on the machine, or that need a package or a key
/// which a worker does not have.
const RESERVED_ARGS: [&str; 10] = [
    "--on-checkpoint-cmd",
    "--resume",
    "--bundle-dir",
    "--artifacts-dir",
    "--checkpoints-dir",
    "--local-base-dir",
    "--events-file",
    "--metrics-out",
    "--tensorboard",
    "--wandb",
];

/// How the worker reads and writes its S3 objects. The rest of the worker does not know which.
pub(super) enum Access<'a> {
    /// With the credentials of the instance's role.
    Role { bucket: &'a str },
    /// Without any credentials: one signed URL per object, as lines of `METHOD KEY URL`. They are
    /// secrets until they expire, so the scripts only give them to `curl` on its standard input.
    Links(&'a str),
}

/// Reads the URLs that `$W/urls` lists.
const LINK_FUNCTIONS: &str = r#"link() {
  local name key url
  while read -r name key url; do
    if [ "$name $key" = "$1 $2" ]; then
      printf 'url = "%s"\n' "$url"
      return 0
    fi
  done < "$W/urls"
  echo "This worker has no link to $1 $2." >&2
  return 1
}
get() { link GET "$1" | curl -fsS --connect-timeout 20 -m 900 -o "$2" -K -; }
put() { link PUT "$2" | curl -fsS --connect-timeout 20 -m 900 -o /dev/null -T "$1" -K -; }
del() { return 1; }"#;

/// One row of the worker's job table.
pub(super) struct WorkerJob {
    pub job_id: String,
    /// The GPU this job is pinned to. `None` leaves it every GPU of the instance.
    pub gpu: Option<usize>,
    pub bundle_sha256: String,
    pub resume_key: Option<String>,
    pub token_key: Option<String>,
    pub train_args: Vec<String>,
}

/// Minutes for `shutdown -h +N` from a limit in hours, rounded up.
pub(super) fn ttl_mins(max_hours: f64) -> Result<u64> {
    if !max_hours.is_finite() || max_hours <= 0.0 || max_hours > MAX_HOURS {
        bail!("The time limit must be more than 0 and at most {MAX_HOURS} hours, not {max_hours}.");
    }
    Ok(((max_hours * 60.0 - 1e-6).ceil() as u64).max(1))
}

/// `value` must have 1 to `max` letters, digits, and characters of `extra`, and start with a
/// letter or digit.
pub(super) fn check_name(what: &str, value: &str, extra: &str, max: usize) -> Result<()> {
    let allowed = |c: char| c.is_ascii_alphanumeric() || extra.contains(c);
    if value.len() > max
        || !value.starts_with(|c: char| c.is_ascii_alphanumeric())
        || !value.chars().all(allowed)
    {
        bail!(
            "{value:?} is not a valid {what}: use at most {max} letters, digits, and `{extra}`, and start with a letter or digit."
        );
    }
    Ok(())
}

/// `args` go to `train.py` word by word through the job table, so they cannot hold spaces, quotes,
/// or anything that a shell reads.
pub(super) fn check_train_args(args: &[String]) -> Result<()> {
    for arg in args {
        let allowed = |c: char| c.is_ascii_alphanumeric() || "_@%+=:,./-".contains(c);
        if arg.is_empty() || arg.len() > 256 || !arg.chars().all(allowed) {
            bail!(
                "The train.py argument {arg:?} cannot go to a remote job: use only letters, digits, and `_@%+=:,./-`."
            );
        }
        // argparse also takes a prefix of an option (`--res` for `--resume`).
        let flag = arg.split('=').next().unwrap_or_default();
        if let Some(reserved) = RESERVED_ARGS
            .iter()
            .find(|r| flag.len() > 2 && r.starts_with(flag))
        {
            bail!(
                "`{arg}` cannot go to a remote job: the worker sets `{reserved}` itself, or does not have what it needs. Leave it out."
            );
        }
    }
    Ok(())
}

/// The script that the user data downloads and sources.
pub(super) fn worker_script(
    prefix: &str,
    jobs: &[WorkerJob],
    keep_warm_mins: u64,
    access: &Access,
) -> Result<String> {
    check_prefix(prefix)?;
    let mut table = String::new();
    for j in jobs {
        check_name("job id", &j.job_id, "_.-", 64)?;
        check_name("SHA-256", &j.bundle_sha256, "", 64)?;
        check_train_args(&j.train_args)?;
        let key = |k: &Option<String>| -> Result<String> {
            match k {
                Some(k) => check_name("S3 key", k, "_.-/", 512).map(|()| k.clone()),
                None => Ok("-".to_string()),
            }
        };
        writeln!(
            table,
            "{} {} {} {} {} {}",
            j.job_id,
            j.gpu.map_or("all".to_string(), |g| g.to_string()),
            j.bundle_sha256,
            key(&j.resume_key)?,
            key(&j.token_key)?,
            j.train_args.join(" ")
        )?;
    }
    let part_bytes = match access {
        // `aws s3 cp` splits a large upload itself.
        Access::Role { .. } => "1T",
        // S3 takes at most 5 GB in one request.
        Access::Links(_) => "5000M",
    };
    Ok(format!(
        "# shellcheck shell=bash\n\
         JOBS_KEY='{prefix}/jobs'\n\
         CHECKPOINTS_KEY='{prefix}/checkpoints'\n\
         PART_BYTES={part_bytes}\n\
         MAX_ARTIFACT_PARTS={MAX_ARTIFACT_PARTS}\n\
         MAX_CHECKPOINT_PARTS={MAX_CHECKPOINT_PARTS}\n\
         KEEP_WARM_MINS={keep_warm_mins}\n\
         cat > \"$W/jobs\" << 'END_OF_JOBS'\n\
         {table}END_OF_JOBS\n\
         {}{WORKER_SH}",
        link_file(access)?
    ))
}

/// The commands that add the URLs to `$W/urls`, which only root can read.
fn link_file(access: &Access) -> Result<String> {
    let Access::Links(links) = access else {
        return Ok(String::new());
    };
    let allowed = |c: char| c.is_ascii_alphanumeric() || " \n-._~/:?&=%".contains(c);
    if !links.chars().all(allowed) || !links.ends_with('\n') {
        bail!("The signed URLs of this launch are not valid.");
    }
    Ok(format!(
        "cat >> \"$W/urls\" << 'END_OF_URLS'\n{links}END_OF_URLS\n"
    ))
}

/// The user data. Its first command is the time limit.
pub(super) fn user_data(
    ttl_mins: u64,
    region: &str,
    boot_log_key: &str,
    worker_key: &str,
    worker_sha256: &str,
    access: &Access,
) -> Result<String> {
    check_name("region", region, "-", 32)?;
    check_name("S3 key", boot_log_key, "_.-/", 512)?;
    check_name("S3 key", worker_key, "_.-/", 512)?;
    check_name("SHA-256", worker_sha256, "", 64)?;
    let functions = match access {
        Access::Role { bucket } => {
            check_name("bucket", bucket, ".-", 63)?;
            format!(
                "get() {{ timeout 900 aws s3 cp \"s3://{bucket}/$1\" \"$2\" --only-show-errors; }}\n\
                 put() {{ timeout 900 aws s3 cp \"$1\" \"s3://{bucket}/$2\" --only-show-errors; }}\n\
                 del() {{ timeout 60 aws s3 rm \"s3://{bucket}/$1\" --only-show-errors; }}"
            )
        }
        Access::Links(_) => LINK_FUNCTIONS.to_string(),
    };
    let script = BOOT_SH
        .replace("@TTL_MINS@", &ttl_mins.to_string())
        .replace("@REGION@", region)
        .replace("@BOOT_LOG@", boot_log_key)
        .replace("@WORKER_KEY@", worker_key)
        .replace("@WORKER_SHA256@", worker_sha256)
        .replace("@URLS@", &link_file(access)?)
        .replace("@ACCESS@", &functions);
    if script.len() > MAX_USER_DATA {
        bail!(
            "The user data has {} bytes, and EC2 takes at most {MAX_USER_DATA}.",
            script.len()
        );
    }
    Ok(script)
}

/// An S3 prefix: names joined by `/`, without a slash at either end.
pub(super) fn check_prefix(prefix: &str) -> Result<()> {
    prefix
        .split('/')
        .try_for_each(|part| check_name("S3 prefix", part, "_.-", 64))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA: &str = "ab";

    fn job(args: &[&str]) -> WorkerJob {
        WorkerJob {
            job_id: "ft_a-1".into(),
            gpu: Some(0),
            bundle_sha256: SHA.into(),
            resume_key: None,
            token_key: Some("runs/jobs/ft_a-1/.hf_token.enc".into()),
            train_args: args.iter().map(|a| a.to_string()).collect(),
        }
    }

    #[test]
    fn the_time_limit_is_the_first_command() {
        let access = Access::Role {
            bucket: "my-bucket",
        };
        for (hours, mins) in [(0.05, 3), (0.001, 1), (1.0, 60), (4.0, 240), (0.51, 31)] {
            assert_eq!(ttl_mins(hours).unwrap(), mins, "{hours} h");
            let script = user_data(mins, "us-west-2", "p/b.log", "p/w.sh", SHA, &access).unwrap();
            let lines: Vec<&str> = script.lines().collect();
            assert_eq!(lines[0], "#!/usr/bin/env bash");
            assert_eq!(lines[1], "set -euo pipefail");
            assert_eq!(
                lines[2],
                format!("shutdown -h +{mins} \"lemmata hard max-runtime TTL\" || poweroff -f")
            );
            for name in ["@TTL", "@REGION", "@BOOT", "@WORKER", "@URLS", "@ACCESS"] {
                assert!(!script.contains(name), "{name} is not filled in:\n{script}");
            }
        }
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, 200.0] {
            assert!(ttl_mins(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_hostile_value_never_reaches_the_script() {
        let access = Access::Role {
            bucket: "my-bucket",
        };
        let script = |j| worker_script("runs", &[j], 0, &access);
        let ok = script(job(&["--eval-steps", "50", "--class-weights=auto"])).unwrap();
        assert!(ok.contains(
            "\nft_a-1 0 ab - runs/jobs/ft_a-1/.hf_token.enc --eval-steps 50 --class-weights=auto\nEND_OF_JOBS\n"
        ));
        for bad in [
            "$(reboot)",
            "`id`",
            "a b",
            "a\nb",
            "a;b",
            "a'b",
            "a\"b",
            "a\\b",
            "",
            "é",
            "a|b",
            "a&b",
            "a>b",
        ] {
            assert!(script(job(&[bad])).is_err(), "argument {bad:?}");
            let id = WorkerJob {
                job_id: bad.into(),
                ..job(&[])
            };
            assert!(script(id).is_err(), "job id {bad:?}");
            let key = WorkerJob {
                resume_key: Some(bad.into()),
                ..job(&[])
            };
            assert!(script(key).is_err(), "key {bad:?}");
            assert!(
                worker_script(bad, &[job(&[])], 0, &access).is_err(),
                "prefix {bad:?}"
            );
            assert!(
                user_data(3, bad, "p/b", "p/w", SHA, &access).is_err(),
                "region {bad:?}"
            );
            let bucket = Access::Role { bucket: bad };
            assert!(
                user_data(3, "us-west-2", "p/b", "p/w", SHA, &bucket).is_err(),
                "bucket {bad:?}"
            );
        }
        for id in ["../x", ".hidden", "-rf", "a/b"] {
            let id = WorkerJob {
                job_id: id.into(),
                ..job(&[])
            };
            assert!(script(id).is_err());
        }
        for prefix in ["/a", "a/", "a//b", "../a", "a/../b"] {
            assert!(check_prefix(prefix).is_err(), "{prefix}");
        }
        // Options that the worker sets, also as a prefix or with `=`.
        for arg in [
            "--resume",
            "--res",
            "--on-checkpoint-cmd",
            "--on-checkpoint-cmd=x",
            "--artifacts-dir=/etc",
        ] {
            assert!(script(job(&[arg])).is_err(), "{arg}");
        }
    }
}
