//! Flags of `lemmata provider`, and of the commands that train on a provider's machines.

use clap::{Args, Subcommand, ValueEnum};
use std::time::Duration;

use crate::provider::aws::AwsOptions;

#[derive(Args, Debug)]
pub struct ProviderArgs {
    #[command(subcommand)]
    pub provider: ProviderCommands,
}

#[derive(Subcommand, Debug)]
pub enum ProviderCommands {
    /// GPU instances in your own AWS account, through the `aws` CLI
    Aws(ProviderAwsArgs),
}

#[derive(Args, Debug)]
pub struct ProviderAwsArgs {
    #[command(flatten)]
    pub aws: AwsArgs,

    /// Print the result as JSON
    #[arg(long, global = true)]
    pub json: bool,

    #[command(subcommand)]
    pub action: AwsCommands,
}

#[derive(Subcommand, Debug)]
pub enum AwsCommands {
    /// Set up your account: a narrow worker role, a security group without inbound ports, and a private bucket
    Init(AwsInitArgs),
    /// Show the setup, the GPU quotas, the current Spot prices, and what is missing
    Status,
    /// List the instances that lemmata started, with their cost and their time limit
    Ls,
    /// Print the log of a job. It comes from the bucket, so it also works after the job ended
    Logs {
        /// Job id, from `provider aws ls`
        job_id: String,
        /// Go on until the job ends
        #[arg(short, long)]
        follow: bool,
    },
    /// Attach to a detached training job (streaming progress, recovering from interruptions, and
    /// downloading and verifying artifacts on completion), or open a shell / follow the log of any job
    Attach {
        /// Job id, from `finetune run --detach` or `provider aws ls`
        job_id: String,
        /// How to show the progress of an attached training job on stderr
        #[arg(long, value_enum, default_value_t)]
        progress: crate::ui::progress::ProgressMode,
        /// Open an interactive SSM shell on the instance (needs the session-manager-plugin) instead
        /// of attaching to a detached training job
        #[arg(long)]
        shell: bool,
    },
    /// Terminate the instance of a job, and record what it cost
    Kill {
        /// Job id, or instance id when several jobs share the instance
        #[arg(required_unless_present = "all")]
        target: Option<String>,
        /// Every instance that this installation started for a job in this account and region
        /// (add --all-owners to include instances started by other installations)
        #[arg(long, conflicts_with = "target")]
        all: bool,
        /// With --all: also stop instances started by other installations or without a LemmataOwner tag
        #[arg(long, requires = "all")]
        all_owners: bool,
    },
    /// Terminate instances of this installation past their time limit, and old ones whose worker
    /// went silent (add --all-owners to include instances started by other installations)
    Gc {
        /// Age from which a silent instance is terminated, such as 90m, 6h, or 2d
        #[arg(long, default_value = "6h", value_parser = duration)]
        older_than: Duration,
        /// Also terminate expired or silent instances started by other installations or without a
        /// LemmataOwner tag
        #[arg(long)]
        all_owners: bool,
        /// Only show what would be terminated
        #[arg(long)]
        dry_run: bool,
    },
}

#[derive(Args, Debug)]
pub struct AwsInitArgs {
    /// Name of the bucket to create (default: the configured one, else a new name)
    #[arg(long)]
    pub bucket: Option<String>,

    /// Use this bucket as it is
    #[arg(long, value_name = "BUCKET", conflicts_with = "bucket")]
    pub use_existing_bucket: Option<String>,

    /// Use this instance profile (name or ARN) for the workers
    #[arg(long, value_name = "ROLE")]
    pub use_existing_role: Option<String>,

    /// Use this security group
    #[arg(long, value_name = "GROUP")]
    pub use_existing_sg: Option<String>,

    /// Give the workers no AWS role: each gets signed links for the files of its own job. For
    /// accounts where you may not create a role
    #[arg(long, conflicts_with = "use_existing_role")]
    pub no_role: bool,

    /// Only show what would be created
    #[arg(long)]
    pub dry_run: bool,
}

/// Where in AWS. What is not given comes from `~/.config/lemmata/providers.toml`, which
/// `lemmata provider aws init` writes, and then from the `aws` CLI's own settings.
#[derive(Args, Debug, Clone, Default)]
pub struct AwsArgs {
    /// Profile of the `aws` CLI (default: its own, such as AWS_PROFILE)
    #[arg(long, global = true, value_name = "PROFILE")]
    pub aws_profile: Option<String>,

    /// AWS region
    #[arg(long, global = true, visible_alias = "region", value_name = "REGION")]
    pub aws_region: Option<String>,

    /// Bucket for the bundles, the logs, the checkpoints, and the artifacts
    #[arg(long, global = true, value_name = "BUCKET")]
    pub aws_s3_bucket: Option<String>,

    /// Subnet of the workers
    #[arg(long, global = true, value_name = "SUBNET")]
    pub aws_subnet: Option<String>,

    /// Security group of the workers
    #[arg(long, global = true, value_name = "GROUP")]
    pub aws_sg: Option<String>,

    /// On-Demand price of an instance type in USD per hour, such as g6.xlarge=0.80, in place of the
    /// built-in one (repeatable). Budgets are reserved at this price
    #[arg(long, global = true, value_name = "TYPE=USD", value_parser = price)]
    pub aws_hourly_usd: Vec<(String, f64)>,
}

impl AwsArgs {
    pub fn options(&self) -> AwsOptions {
        AwsOptions {
            profile: self.aws_profile.clone(),
            region: self.aws_region.clone(),
            s3_bucket: self.aws_s3_bucket.clone(),
            subnet: self.aws_subnet.clone(),
            security_group: self.aws_sg.clone(),
            hourly_usd: self.aws_hourly_usd.clone(),
            ..AwsOptions::default()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ProviderName {
    Aws,
}

/// Training on a rented GPU in place of this host.
#[derive(Args, Debug, Clone, Default)]
pub struct RemoteArgs {
    /// Train on a rented GPU in place of this host. Set it up once with `lemmata provider aws init`
    #[arg(long, value_enum)]
    pub provider: Option<ProviderName>,

    /// With --provider: the instance type (default: from the size of the base model)
    #[arg(long, requires = "provider", value_name = "TYPE")]
    pub instance_type: Option<String>,

    /// With --provider: no Spot instance. By default a Spot instance starts, and an On-Demand one
    /// when Spot has no capacity
    #[arg(long, requires = "provider")]
    pub on_demand: bool,

    /// With --provider: keep the machine for some minutes after the training, to look at it
    #[arg(long, requires = "provider")]
    pub keep_warm: bool,

    /// With --provider: send HF_TOKEN to the worker, for a gated or private base. It travels
    /// encrypted, and it is deleted as soon as the worker has read it
    #[arg(long, requires = "provider")]
    pub send_hf_token: bool,

    #[command(flatten)]
    pub aws: AwsArgs,
}

/// `finetune run --provider`.
#[derive(Args, Debug, Clone, Default)]
pub struct FinetuneRemoteArgs {
    #[command(flatten)]
    pub on: RemoteArgs,

    /// With --provider: the machine shuts itself down after this many hours, whatever happens
    /// (default: `max_hours_default` in providers.toml, 4)
    #[arg(long, requires = "provider", value_name = "HOURS")]
    pub max_hours: Option<f64>,

    /// With --provider: refuse to start when this run could cost more than this in total
    #[arg(long, requires = "provider", value_name = "USD")]
    pub budget_usd: Option<f64>,

    /// With --provider: launch the training instance, write job metadata atomically, print the
    /// job id and `attach` command, and exit while the instance trains
    #[arg(long, requires = "provider")]
    pub detach: bool,
}

fn price(s: &str) -> Result<(String, f64), String> {
    let (name, usd) = s.split_once('=').ok_or("write TYPE=USD")?;
    match usd.parse::<f64>() {
        Ok(p) if p.is_finite() && p > 0.0 => Ok((name.to_string(), p)),
        _ => Err(format!("{usd} is not a price above 0")),
    }
}

/// `90m`, `6h`, or `2d`.
fn duration(s: &str) -> Result<Duration, String> {
    let secs = match s.char_indices().last() {
        Some((at, 'm')) => (&s[..at], 60),
        Some((at, 'h')) => (&s[..at], 3600),
        Some((at, 'd')) => (&s[..at], 86400),
        _ => return Err("write a number and m, h, or d, such as 6h".into()),
    };
    let n: u64 = secs.0.parse().map_err(|_| "write a whole number")?;
    let secs = n.checked_mul(secs.1).ok_or("that is too long")?;
    Ok(Duration::from_secs(secs))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_and_prices_are_read_strictly() {
        assert_eq!(duration("90m"), Ok(Duration::from_secs(5400)));
        assert_eq!(duration("6h"), Ok(Duration::from_secs(21600)));
        assert_eq!(duration("2d"), Ok(Duration::from_secs(172800)));
        for bad in [
            "",
            "6",
            "h",
            "-1h",
            "1.5h",
            "6 h",
            "6s",
            "99999999999999999999d",
            "6ä",
        ] {
            assert!(duration(bad).is_err(), "{bad}");
        }
        assert_eq!(price("g6.xlarge=0.8"), Ok(("g6.xlarge".into(), 0.8)));
        for bad in [
            "g6.xlarge",
            "g6.xlarge=",
            "g6.xlarge=0",
            "g6.xlarge=-1",
            "g6.xlarge=NaN",
        ] {
            assert!(price(bad).is_err(), "{bad}");
        }
    }
}
