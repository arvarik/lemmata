//! `lemmata provider aws init`: the worker's role, its security group, the bucket, and the
//! configuration file.
//!
//! The role comes first, because it is what accounts refuse most often, and then nothing else is
//! there yet. A second `init` finds what the first one made by its `ManagedBy=lemmata` tag and goes
//! on from there. It never changes anything without that tag.

use anyhow::{Context, Result, anyhow, bail};
use serde::Serialize;
use serde_json::{Value, json};
use std::path::PathBuf;

use super::{
    AwsCli, AwsConfig, AwsError, AwsProvider, Identity, check_bucket, check_id, filters, list,
    text, unique_id,
};

/// Name of the role, of its instance profile, and of the security group.
const NAME: &str = "lemmata-gpu-worker";

const REFUSED: [&str; 4] = [
    "AccessDenied",
    "AccessDeniedException",
    "InvalidClientTokenId",
    "UnauthorizedOperation",
];
const MISSING: [&str; 4] = ["NoSuchEntity", "NoSuchBucket", "404", "NotFound"];

#[derive(Debug, Clone, Default)]
pub struct InitOptions {
    /// `--bucket`: create this bucket. Default: the configured one, else a new name.
    pub bucket: Option<String>,
    /// `--use-existing-bucket`
    pub existing_bucket: Option<String>,
    /// `--use-existing-role`: name or ARN of an instance profile.
    pub existing_role: Option<String>,
    /// `--use-existing-sg`
    pub existing_security_group: Option<String>,
    /// `--no-role`: workers get signed URLs for the objects of their job, and no credentials.
    pub no_role: bool,
    /// `--dry-run`: only read, and report what would be done.
    pub dry_run: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct InitReport {
    pub identity: Identity,
    pub region: String,
    /// What was done, or with `dry_run` what would be done, such as `create the bucket my-bucket`.
    pub actions: Vec<String>,
    pub warnings: Vec<String>,
    pub config_path: PathBuf,
    pub config: AwsConfig,
}

/// Who may use the role: EC2 instances.
pub fn trust_policy() -> Value {
    json!({
        "Version": "2012-10-17",
        "Statement": [{
            "Effect": "Allow",
            "Principal": {"Service": "ec2.amazonaws.com"},
            "Action": "sts:AssumeRole",
        }],
    })
}

/// All that a worker with a role may do: open Session Manager sessions, and use its own prefix of
/// one bucket. `AmazonSSMManagedInstanceCore` would also let it read every parameter of the account.
pub fn worker_policy(bucket: &str, prefix: &str) -> Value {
    json!({
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "Sessions",
                "Effect": "Allow",
                "Action": [
                    "ssm:UpdateInstanceInformation",
                    "ssmmessages:CreateControlChannel",
                    "ssmmessages:CreateDataChannel",
                    "ssmmessages:OpenControlChannel",
                    "ssmmessages:OpenDataChannel",
                    "ec2messages:AcknowledgeMessage",
                    "ec2messages:DeleteMessage",
                    "ec2messages:FailMessage",
                    "ec2messages:GetEndpoint",
                    "ec2messages:GetMessages",
                    "ec2messages:SendReply",
                ],
                "Resource": "*",
            },
            {
                "Sid": "Objects",
                "Effect": "Allow",
                "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
                "Resource": format!("arn:aws:s3:::{bucket}/{prefix}/*"),
            },
            {
                "Sid": "List",
                "Effect": "Allow",
                "Action": "s3:ListBucket",
                "Resource": format!("arn:aws:s3:::{bucket}"),
                "Condition": {"StringLike": {"s3:prefix": format!("{prefix}/*")}},
            },
        ],
    })
}

/// Does the steps, or only lists them.
struct Steps<'a> {
    cli: &'a AwsCli,
    dry_run: bool,
    done: Vec<String>,
    /// Commands that delete what the steps created, oldest first.
    undo: Vec<String>,
}

impl Steps<'_> {
    fn change(&mut self, what: String, undo: String, args: &[&str]) -> Result<Value, AwsError> {
        let out = match self.dry_run {
            true => Value::Null,
            false => self.cli.json(args)?,
        };
        self.done.push(what);
        if !undo.is_empty() {
            self.undo.push(undo);
        }
        Ok(out)
    }

    /// The answer to a question, or `None` when the thing does not exist.
    fn find(&self, args: &[&str]) -> Result<Option<Value>, AwsError> {
        match self.cli.json(args) {
            Ok(v) => Ok(Some(v)),
            Err(e) if e.is(&MISSING) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

fn is_ours(tags: &[Value]) -> bool {
    tags.iter()
        .any(|t| t["Key"] == "ManagedBy" && t["Value"] == "lemmata")
}

impl AwsProvider {
    /// Sets up the account for workers, and writes `providers.toml`. When a step fails, the error
    /// names everything that the call had created.
    pub fn init(&mut self, opts: &InitOptions) -> Result<InitReport> {
        if opts.no_role && opts.existing_role.is_some() {
            bail!("Use --no-role or --use-existing-role, not both.");
        }
        let identity = self.identity()?;
        let bucket = [&opts.existing_bucket, &opts.bucket, &self.config.s3_bucket]
            .into_iter()
            .find_map(Option::clone)
            .unwrap_or_else(|| format!("lemmata-{}", unique_id()));
        check_bucket(&bucket)?;

        let cli = self.cli.clone();
        let mut steps = Steps {
            cli: &cli,
            dry_run: opts.dry_run,
            done: Vec::new(),
            undo: Vec::new(),
        };
        let mut warnings = Vec::new();
        if let Err(e) = self.set_up(opts, &identity, &bucket, &mut steps, &mut warnings) {
            if opts.dry_run || steps.undo.is_empty() {
                return Err(e);
            }
            steps.undo.reverse();
            return Err(e.context(format!(
                "`init` stopped half way. Run it again to go on, or delete what it created:\n  {}\nIt stopped because",
                steps.undo.join("\n  ")
            )));
        }
        Ok(InitReport {
            identity,
            region: self.region.clone(),
            actions: steps.done,
            warnings,
            config_path: self.config_path.clone(),
            config: self.config.clone(),
        })
    }

    fn set_up(
        &mut self,
        opts: &InitOptions,
        identity: &Identity,
        bucket: &str,
        steps: &mut Steps,
        warnings: &mut Vec<String>,
    ) -> Result<()> {
        self.config.region = Some(self.region.clone());
        self.config.s3_bucket = Some(bucket.to_string());
        self.config.instance_profile = Some(match &opts.existing_role {
            _ if opts.no_role => String::new(),
            Some(role) => {
                check_role(steps, role, warnings)?;
                role.clone()
            }
            None => {
                let prefix = &self.config.s3_prefix;
                make_role(steps, bucket, prefix).map_err(|e| match e.is(&REFUSED) {
                    true => anyhow!(refusal(&e, identity, bucket, prefix)),
                    false => e.into(),
                })?;
                NAME.to_string()
            }
        });

        let group = match &opts.existing_security_group {
            Some(id) => {
                check_id("security group", id, "sg-")?;
                Some(id.clone())
            }
            None => self.make_group(steps).context(
                "Cannot set up the security group. You can pass one with --use-existing-sg: it needs outbound HTTPS (TCP 443) and no inbound rule",
            )?,
        };
        // A dry run that would create the group has nothing to look at yet.
        if let Some(id) = group {
            warnings.extend(group_warnings(&id, &self.describe_group(&id)?));
            self.config.security_group_id = Some(id);
            match self.subnets() {
                Ok(subnets) => warnings.extend(subnets.into_iter().filter_map(|s| s.problem)),
                Err(e) => warnings.push(format!("{e:#}")),
            }
        }

        if opts.existing_bucket.is_some() {
            self.cli
                .json(&["s3api", "head-bucket", "--bucket", bucket])
                .with_context(|| format!("The bucket {bucket} cannot be used"))?;
            warnings.extend(self.bucket_warnings()?);
        } else {
            self.make_bucket(steps, bucket)
                .context("Cannot set up the bucket. You can pass one with --use-existing-bucket")?;
        }
        self.config.check()?;
        self.save_config(steps)
    }

    fn describe_group(&self, id: &str) -> Result<Value, AwsError> {
        let ask = ["ec2", "describe-security-groups", "--group-ids", id];
        Ok(self.cli.json(&ask)?["SecurityGroups"][0].clone())
    }

    /// A security group without inbound rules, which lets only HTTPS out. `None` in a dry run that
    /// would create it.
    fn make_group(&self, steps: &mut Steps) -> Result<Option<String>> {
        let vpc = match self.config.subnet_ids.first() {
            Some(subnet) => {
                let ask = ["ec2", "describe-subnets", "--subnet-ids", subnet];
                text(&self.cli.json(&ask)?, "/Subnets/0/VpcId")
            }
            None => {
                let default = filters(&[("is-default", &["true"])]);
                let ask = ["ec2", "describe-vpcs", "--filters", &default];
                text(&self.cli.json(&ask)?, "/Vpcs/0/VpcId")
            }
        };
        if vpc.is_empty() {
            bail!(
                "{} has no default VPC. Name a subnet of the right VPC with --aws-subnet.",
                self.region
            );
        }
        let ours = filters(&[
            ("vpc-id", &[&vpc]),
            ("group-name", &[NAME]),
            ("tag:ManagedBy", &["lemmata"]),
        ]);
        let ask = ["ec2", "describe-security-groups", "--filters", &ours];
        let mut id = text(&self.cli.json(&ask)?, "/SecurityGroups/0/GroupId");
        if id.is_empty() {
            let tags = json!([{
                "ResourceType": "security-group",
                "Tags": [{"Key": "ManagedBy", "Value": "lemmata"}],
            }]);
            let made = steps.change(
                format!(
                    "create the security group {NAME} in {vpc}: nothing in, and only HTTPS out"
                ),
                String::new(),
                &[
                    "ec2",
                    "create-security-group",
                    "--group-name",
                    NAME,
                    "--description",
                    "lemmata workers: nothing in, HTTPS out",
                    "--vpc-id",
                    &vpc,
                    "--tag-specifications",
                    &tags.to_string(),
                ],
            )?;
            if steps.dry_run {
                return Ok(None);
            }
            id = text(&made, "/GroupId");
            steps.undo.push(format!(
                "aws ec2 delete-security-group --region {} --group-id {id}",
                self.region
            ));
            let wait = ["ec2", "wait", "security-group-exists", "--group-ids", &id];
            self.cli.run(&wait, &[])?;
        }
        // AWS gives a new group a rule that lets everything out.
        let group = self.describe_group(&id)?;
        let egress = list(&group, "IpPermissionsEgress");
        let is_https =
            |r: &Value| r["IpProtocol"] == "tcp" && r["FromPort"] == 443 && r["ToPort"] == 443;
        if !egress.iter().any(is_https) {
            let https = json!([{
                "IpProtocol": "tcp",
                "FromPort": 443,
                "ToPort": 443,
                "IpRanges": [{"CidrIp": "0.0.0.0/0"}],
                "Ipv6Ranges": [{"CidrIpv6": "::/0"}],
            }]);
            steps.change(
                format!("let HTTPS out of {id}"),
                String::new(),
                &[
                    "ec2",
                    "authorize-security-group-egress",
                    "--group-id",
                    &id,
                    "--ip-permissions",
                    &https.to_string(),
                ],
            )?;
        }
        let open: Vec<&Value> = egress.iter().filter(|r| r["IpProtocol"] == "-1").collect();
        if !open.is_empty() {
            steps.change(
                format!("let nothing else out of {id}"),
                String::new(),
                &[
                    "ec2",
                    "revoke-security-group-egress",
                    "--group-id",
                    &id,
                    "--ip-permissions",
                    &json!(open).to_string(),
                ],
            )?;
        }
        Ok(Some(id))
    }

    /// A bucket that is never public, and whose checkpoints expire.
    fn make_bucket(&self, steps: &mut Steps, bucket: &str) -> Result<()> {
        let none = String::new;
        let found = steps
            .find(&["s3api", "head-bucket", "--bucket", bucket])
            .map_err(|e| match e.is(&["403"]) {
                true => anyhow!("The bucket {bucket} belongs to somebody else, or you may not use it. Choose another name. {e}"),
                false => e.into(),
            })?;
        if found.is_none() {
            let place = format!("LocationConstraint={}", self.region);
            let mut create = vec!["s3api", "create-bucket", "--bucket", bucket];
            // S3 does not take us-east-1 here: it is the default.
            if self.region != "us-east-1" {
                create.extend(["--create-bucket-configuration", &place]);
            }
            let undo = format!(
                "aws s3api delete-bucket --region {} --bucket {bucket}",
                self.region
            );
            steps.change(format!("create the bucket {bucket}"), undo, &create)?;
            steps.change(
                format!("tag {bucket} with ManagedBy=lemmata"),
                none(),
                &[
                    "s3api",
                    "put-bucket-tagging",
                    "--bucket",
                    bucket,
                    "--tagging",
                    "TagSet=[{Key=ManagedBy,Value=lemmata}]",
                ],
            )?;
        } else {
            let ask = ["s3api", "get-bucket-tagging", "--bucket", bucket];
            let tags = self.cli.json(&ask).unwrap_or_default();
            if !is_ours(list(&tags, "TagSet")) {
                bail!(
                    "The bucket {bucket} exists, and `lemmata provider aws init` did not create it. To use it as it is, pass --use-existing-bucket {bucket}."
                );
            }
        }
        steps.change(
            format!("block public access to {bucket}"),
            none(),
            &[
                "s3api",
                "put-public-access-block",
                "--bucket",
                bucket,
                "--public-access-block-configuration",
                "BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true",
            ],
        )?;
        // A bucket that has rules keeps them: this request would replace them all.
        let rules = [
            "s3api",
            "get-bucket-lifecycle-configuration",
            "--bucket",
            bucket,
        ];
        if self.cli.json(&rules).is_err() {
            let prefix = format!("{}/checkpoints/", self.config.s3_prefix);
            let expire = json!({"Rules": [{
                "ID": "lemmata-checkpoints",
                "Status": "Enabled",
                "Filter": {"Prefix": prefix},
                "Expiration": {"Days": 30},
            }]});
            steps.change(
                format!("delete checkpoints in {bucket}/{prefix} after 30 days"),
                none(),
                &[
                    "s3api",
                    "put-bucket-lifecycle-configuration",
                    "--bucket",
                    bucket,
                    "--lifecycle-configuration",
                    &expire.to_string(),
                ],
            )?;
        }
        Ok(())
    }

    /// What is wrong with the bucket. An account may refuse these questions.
    pub(super) fn bucket_warnings(&self) -> Result<Vec<String>> {
        let bucket = self.bucket()?;
        let mut warnings = Vec::new();
        let ask = ["s3api", "get-public-access-block", "--bucket", bucket];
        let public = match self.cli.json(&ask) {
            Ok(v) => [
                "BlockPublicAcls",
                "IgnorePublicAcls",
                "BlockPublicPolicy",
                "RestrictPublicBuckets",
            ]
            .iter()
            .any(|k| v["PublicAccessBlockConfiguration"][k] == false),
            Err(e) => e.is(&["NoSuchPublicAccessBlockConfiguration"]),
        };
        if public {
            warnings.push(format!("The bucket {bucket} does not block public access."));
        }
        if self.is_versioned().is_ok_and(|v| v) {
            warnings.push(format!(
                "The bucket {bucket} keeps old versions of deleted objects, so a job that needs a Hugging Face token is refused."
            ));
        }
        Ok(warnings)
    }

    fn save_config(&self, steps: &mut Steps) -> Result<()> {
        let path = &self.config_path;
        steps.done.push(format!("write {}", path.display()));
        if steps.dry_run {
            return Ok(());
        }
        let save = || -> Result<()> {
            use std::io::Write;
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            // The old file may hold comments that a person wrote.
            if path.exists() {
                std::fs::copy(path, path.with_extension("toml.bak"))?;
            }
            let text = self.config.to_toml();
            crate::engine::cache::replace_file(path, |out| Ok(out.write_all(text.as_bytes())?))
        };
        save().with_context(|| format!("Cannot write {}", path.display()))
    }
}

/// The role with its inline policy, and its instance profile. The policy has the name of the
/// bucket, so a second bucket does not take the first one away.
fn make_role(steps: &mut Steps, bucket: &str, prefix: &str) -> Result<(), AwsError> {
    let tag = "Key=ManagedBy,Value=lemmata";
    match steps.find(&["iam", "get-role", "--role-name", NAME])? {
        Some(v) if is_ours(list(&v["Role"], "Tags")) => {}
        Some(_) => {
            return Err(AwsError {
                code: None,
                message: format!(
                    "A role named {NAME} exists, and lemmata did not create it. To use it as it is, pass --use-existing-role {NAME}."
                ),
            });
        }
        None => {
            steps.change(
                format!("create the IAM role {NAME}"),
                format!("aws iam delete-role --role-name {NAME}"),
                &[
                    "iam",
                    "create-role",
                    "--role-name",
                    NAME,
                    "--tags",
                    tag,
                    "--assume-role-policy-document",
                    &trust_policy().to_string(),
                ],
            )?;
        }
    }
    let policy_name = policy_name(bucket);
    steps.change(
        format!("allow {NAME} to open sessions and to use {bucket}/{prefix}/"),
        format!("aws iam delete-role-policy --role-name {NAME} --policy-name {policy_name}"),
        &[
            "iam",
            "put-role-policy",
            "--role-name",
            NAME,
            "--policy-name",
            &policy_name,
            "--policy-document",
            &worker_policy(bucket, prefix).to_string(),
        ],
    )?;
    let profile = steps.find(&[
        "iam",
        "get-instance-profile",
        "--instance-profile-name",
        NAME,
    ])?;
    if profile.is_none() {
        steps.change(
            format!("create the instance profile {NAME}"),
            format!("aws iam delete-instance-profile --instance-profile-name {NAME}"),
            &[
                "iam",
                "create-instance-profile",
                "--instance-profile-name",
                NAME,
                "--tags",
                tag,
            ],
        )?;
    }
    if profile.is_none_or(|p| list(&p["InstanceProfile"], "Roles").is_empty()) {
        steps.change(
            format!("put the role {NAME} into its instance profile"),
            format!(
                "aws iam remove-role-from-instance-profile --instance-profile-name {NAME} --role-name {NAME}"
            ),
            &[
                "iam",
                "add-role-to-instance-profile",
                "--instance-profile-name",
                NAME,
                "--role-name",
                NAME,
            ],
        )?;
    }
    Ok(())
}

fn policy_name(bucket: &str) -> String {
    format!("lemmata-{bucket}")
}

fn check_role(steps: &Steps, role: &str, warnings: &mut Vec<String>) -> Result<()> {
    let name = role.rsplit('/').next().unwrap_or(role);
    match steps.find(&[
        "iam",
        "get-instance-profile",
        "--instance-profile-name",
        name,
    ]) {
        Ok(Some(_)) => {}
        Ok(None) => bail!(
            "There is no instance profile named {name}. EC2 takes a role only through an instance profile: create one, and add the role to it."
        ),
        Err(e) => warnings.push(format!("The instance profile {name} was not checked. {e}")),
    }
    Ok(())
}

fn group_warnings(id: &str, group: &Value) -> Vec<String> {
    let mut warnings = Vec::new();
    if !list(group, "IpPermissions").is_empty() {
        warnings.push(format!(
            "The security group {id} lets connections in. A worker needs none."
        ));
    }
    let lets_https_out = |r: &Value| {
        let from = r["FromPort"].as_u64().unwrap_or(0);
        let to = r["ToPort"].as_u64().unwrap_or(u64::MAX);
        r["IpProtocol"] == "-1" || (r["IpProtocol"] == "tcp" && (from..=to).contains(&443))
    };
    if !list(group, "IpPermissionsEgress")
        .iter()
        .any(lets_https_out)
    {
        warnings.push(format!(
            "The security group {id} does not let HTTPS (TCP 443) out, and a worker needs it."
        ));
    }
    warnings
}

/// What a person can do when the account does not let them create the role.
fn refusal(e: &AwsError, identity: &Identity, bucket: &str, prefix: &str) -> String {
    let why = match e.is(&["InvalidClientTokenId"]) {
        true => {
            "The credentials are valid, but IAM takes a session token only from a session that was started with MFA."
        }
        false => "These credentials do not have the permission.",
    };
    let pretty = |v: Value| serde_json::to_string_pretty(&v).unwrap_or_default();
    format!(
        "The worker's role cannot be created. {e}
{why} There are three ways to go on.

1. Run workers without a role. They get no AWS credentials, only signed links to the files of their job. `logs` works with them, `attach` does not.

lemmata provider aws init --no-role

2. Ask an administrator to create the role. These are the two files and the commands:

cat > trust.json << 'END'
{trust}
END
cat > policy.json << 'END'
{policy}
END
aws iam create-role --role-name {NAME} --assume-role-policy-document file://trust.json
aws iam put-role-policy --role-name {NAME} --policy-name {policy_name} --policy-document file://policy.json
aws iam create-instance-profile --instance-profile-name {NAME}
aws iam add-role-to-instance-profile --instance-profile-name {NAME} --role-name {NAME}

To start instances with the role, you need iam:PassRole on arn:aws:iam::{account}:role/{NAME}. Then run:

lemmata provider aws init --use-existing-role {NAME} --bucket {bucket}

3. Use what you have. The role needs the two policies above.

lemmata provider aws init --use-existing-role ROLE --use-existing-sg GROUP --use-existing-bucket BUCKET",
        trust = pretty(trust_policy()),
        policy = pretty(worker_policy(bucket, prefix)),
        policy_name = policy_name(bucket),
        account = identity.account,
    )
}
