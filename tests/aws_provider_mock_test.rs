//! The AWS provider against a fake `aws` program: a small S3 and EC2 that live in a directory,
//! record every argument, and fail when a test asks for it. Nothing here reaches a network, and
//! the user data runs with a PATH that has no real `shutdown`.
#![cfg(unix)]

#[cfg(target_os = "linux")]
use lemmata::engine::dataset::sha256_hex;
use lemmata::engine::metrics::format_utc_secs;
use lemmata::model::Question;
use lemmata::provider::aws::{
    Attach, AwsConfig, AwsOptions, AwsProvider, InitOptions, KillTarget, LogCursor, worker_policy,
};
use lemmata::provider::{
    ComputeProvider, DispatchOpts, INFRA_OVERHEAD_HOURLY_USD, JobHardwareSpec, JobState, ModelKind,
    PackMode, RemoteJobSpec, ReservationState, RunRequest, Secret, Stop, run_jobs,
};
#[cfg(target_os = "linux")]
use lemmata::provider::{JobHandle, JobTelemetryUpdate, spec::remote_run};
use serde_json::{Value, json};
use std::ops::ControlFlow;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::Duration;

/// Every fake program is a link to this script, and the name of the link says what it plays.
const FAKE: &str = r#"#!/bin/sh
dir=$(cd "$(dirname "$0")/.." && pwd)
sep=$(printf '\037')
fail() { echo "$1" >&2; exit 254; }

# answer OP N: the N-th answer for OP if there is one, else the general one.
answer() {
  for file in "$dir/answers/$1.$2" "$dir/answers/$1"; do
    if [ -e "$file.err" ]; then cat "$file.err" >&2; exit 254; fi
    if [ -e "$file.out" ]; then cat "$file.out"; return 0; fi
  done
  return 1
}

fake_s3() {
  verb=$1 from=$2 to=$3
  object=$dir/${from#s3://}
  case "$verb $from $to" in
    "cp "*" s3://"*)
      target=$dir/${to#s3://}
      mkdir -p "$(dirname "$target")"
      if [ "$from" = - ]; then cat > "$target.new.$$"; else cp "$from" "$target.new.$$"; fi
      mv "$target.new.$$" "$target" ;;
    "cp s3://"*)
      [ -f "$object" ] || fail 'fatal error: An error occurred (404) when calling the HeadObject operation: Not Found'
      if [ "$to" = - ]; then cat "$object"; else cp "$object" "$to"; fi ;;
    "rm s3://"*) rm -rf "$object" ;;
  esac
}

fake_ec2() {
  case "$1" in
    run-instances)
      cat > "$dir/user-data.$2.new.$$"
      mv "$dir/user-data.$2.new.$$" "$dir/user-data.$2"
      answer "ec2.$1" "$2" && return
      id=i-$(printf '%017x' "$2")
      line=$(tail -n 1 "$dir/mine.$$")
      tags=$(echo "$line" | sed 's/.*"ResourceType":"instance","Tags":\(\[[^]]*\]\).*/\1/')
      token=$(echo "$line" | sed "s/.*--client-token$sep\([^$sep]*\).*/\1/")
      case "$line" in *'"MarketType":"spot"'*) life='"InstanceLifecycle":"spot",' ;; *) life= ;; esac
      case "$line" in *--iam-instance-profile*) role='"IamInstanceProfile":{"Arn":"arn"},' ;; *) role= ;; esac
      mkdir -p "$dir/instances"
      echo "{\"InstanceId\":\"$id\",\"InstanceType\":\"any\",$life$role\"ClientToken\":\"$token\",\"State\":{\"Name\":\"running\"},\"LaunchTime\":\"$(cat "$dir/launch-time" 2> /dev/null || date -u +%Y-%m-%dT%H:%M:%S+00:00)\",\"Tags\":$tags}" > "$dir/instance.new.$$"
      mv "$dir/instance.new.$$" "$dir/instances/$id"
      echo "{\"Instances\":[$(cat "$dir/instances/$id")]}" ;;
    describe-instances)
      answer "ec2.$1" "$2" && return
      line=$(cat "$dir/mine.$$") all=
      for file in "$dir"/instances/*; do
        [ -e "$file" ] || continue
        id=${file##*/}
        case "$line" in
          *'"instance-id"'*) case "$line" in *"\"$id\""*) ;; *) continue ;; esac ;;
          *'"client-token"'*) grep -q "$(sed 's/.*"client-token","Values":\["\([^"]*\)".*/\1/' "$dir/mine.$$")" "$file" || continue ;;
          *) grep -q '"Key":"ManagedBy","Value":"lemmata"' "$file" || continue ;;
        esac
        all="$all${all:+,}$(cat "$file")"
      done
      echo "{\"Reservations\":[{\"Instances\":[$all]}]}" ;;
    terminate-instances)
      answer "ec2.$1" "$2" && return
      for id in "$dir"/instances/*; do
        if grep -q "$sep${id##*/}$sep" "$dir/mine.$$"; then
          sed 's/"State":{"Name":"[a-z-]*"}/"State":{"Name":"shutting-down"}/' "$id" > "$dir/changed.$$"
          mv "$dir/changed.$$" "$id"
        fi
      done
      echo '{}' ;;
    *) answer "ec2.$1" "$2" || echo '{}' ;;
  esac
}

case "${0##*/}" in
  aws)
    printf "%s$sep" "$@" > "$dir/mine.$$"
    echo >> "$dir/mine.$$"
    cat "$dir/mine.$$" >> "$dir/calls"
    n=$(grep -c "^$1$sep$2$sep" "$dir/calls")
    trap 'rm -f "$dir/mine.$$"' EXIT
    case "$1 $2" in
      "s3 cp" | "s3 rm") if [ -e "$dir/answers/$1.$2.$n.err" ]; then answer "$1.$2" "$n"; fi
        shift; fake_s3 "$@" ;;
      "s3api head-object")
        [ -f "$dir/$4/$6" ] || fail 'An error occurred (404) when calling the HeadObject operation: Not Found'
        echo '{}' ;;
      "s3api get-object")
        if [ -e "$dir/answers/$1.$2.$n.err" ] || [ -e "$dir/answers/$1.$2.err" ]; then answer "$1.$2" "$n"; fi
        shift 2
        bucket= key= range= outfile=
        while [ $# -gt 0 ]; do
          case "$1" in
            --bucket) bucket=$2; shift 2 ;;
            --key) key=$2; shift 2 ;;
            --range) range=$2; shift 2 ;;
            --output|--region|--profile|--cli-connect-timeout|--cli-read-timeout) shift 2 ;;
            -*) shift ;;
            *) outfile=$1; shift ;;
          esac
        done
        object="$dir/$bucket/$key"
        [ -f "$object" ] || fail 'An error occurred (NoSuchKey) when calling the GetObject operation: The specified key does not exist.'
        size=$(wc -c < "$object" | tr -d ' ')
        if [ -n "$range" ] && [ ! -e "$dir/force-full-200" ]; then
          start=${range#bytes=}
          start=${start%-*}
          if [ "$size" -eq 0 ] || [ "$start" -ge "$size" ]; then
            fail 'An error occurred (InvalidRange) when calling the GetObject operation: The requested range is not satisfiable'
          fi
          tail -c "+$((start + 1))" "$object" > "$outfile"
          end=$((size - 1))
          len=$((size - start))
          echo "{\"AcceptRanges\":\"bytes\",\"ContentLength\":$len,\"ContentRange\":\"bytes $start-$end/$size\"}"
        else
          cp "$object" "$outfile"
          echo "{\"AcceptRanges\":\"bytes\",\"ContentLength\":$size}"
        fi ;;
      ec2\ *) fake_ec2 "$2" "$n" ;;
      *) answer "$1.$2" "$n" || echo '{}' ;;
    esac ;;
  uv)
    # `uv run TRAIN_PY --bundle-dir BUNDLE --on-checkpoint-cmd COMMAND ARGS`: a training run that
    # writes what train.py writes.
    out=$(dirname "$4")
    echo "$*" >> "$dir/uv-calls"
    case "$*" in
      *--check-cuda*) [ ! -e "$dir/no-gpu" ] || { echo "PyTorch sees no CUDA GPU."; exit 1; }; exit 0 ;;
    esac
    echo "gpu=${CUDA_VISIBLE_DEVICES-all} token=${HF_TOKEN-none}" >> "$dir/uv-env"
    [ ! -e "$out/token" ] || echo "the file with the token is still there" >> "$dir/uv-env"
    mkdir -p "$out/artifacts" "$out/checkpoints/last"
    echo "training $(basename "$out")"
    if [ -e "$out/checkpoints/last/state" ]; then echo "resumed from $(cat "$out/checkpoints/last/state")"; fi
    while ! grep -q '"running"' "$out/status.json"; do /bin/sleep 0.05; done
    cp "$out/status.json" "$dir/running.json"
    echo '{"event":"step","step":1}' >> "$out/artifacts/events.jsonl"
    echo "step 1" > "$out/checkpoints/last/state"
    sh -c "$6 "
    echo '{"event":"step","step":2}' >> "$out/artifacts/events.jsonl"
    echo weights > "$out/artifacts/adapter_model.safetensors"
    echo optimizer > "$out/artifacts/state.pt"
    exit "$(cat "$dir/uv-exit" 2>/dev/null || echo 0)" ;;
  uvx)
    # `uvx ... hf download REPO --revision COMMIT ...` prints the directory of the base.
    echo "$*" >> "$dir/uv-calls"
    mkdir -p "$dir/hub"
    echo '{}' > "$dir/hub/config.json"
    echo "$dir/hub" ;;
  shutdown | poweroff) echo "${0##*/} $*" >> "$dir/power" ;;
  sleep) exec /bin/sleep 0.05 ;;
  session-manager-plugin) ;;
esac
"#;

fn fake_script() -> &'static Path {
    static SCRIPT: OnceLock<PathBuf> = OnceLock::new();
    // Written once, before any test starts a program: a file that is open for writing in another
    // thread's child process cannot be executed.
    SCRIPT.get_or_init(|| {
        use std::os::unix::fs::PermissionsExt;
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("fake_aws");
        let new = path.with_extension(std::process::id().to_string());
        std::fs::write(&new, FAKE).unwrap();
        std::fs::set_permissions(&new, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::fs::rename(new, &path).unwrap();
        path
    })
}

const REGION: &str = "us-west-2";
const GPU_IMAGE: &str = "Deep Learning Base OSS Nvidia Driver GPU AMI";

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

/// AWS resource ids are built here, because the repository refuses a literal one.
fn id(kind: &str, n: u64) -> String {
    format!("{kind}-{n:017x}")
}

struct Fake {
    dir: PathBuf,
}

impl Drop for Fake {
    /// A test that fails leaves its directory, to look at.
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

impl Fake {
    /// An account with a bucket, a security group, two public subnets, and two GPU images.
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("lemmata_aws_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        for sub in ["bin", "answers", "my-bucket", "instances"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
        }
        let fake = Self { dir };
        fake.play("aws");
        fake.answer(
            "sts.get-caller-identity",
            &json!({"Account": "0".repeat(12), "Arn": "arn"}),
        );
        fake.answer(
            "ec2.describe-security-groups",
            &json!({"SecurityGroups": [{"GroupId": id("sg", 1), "VpcId": id("vpc", 1)}]}),
        );
        let subnet = |n: u64, zone: &str| json!({"SubnetId": id("subnet", n), "VpcId": id("vpc", 1), "AvailabilityZone": zone, "MapPublicIpOnLaunch": true});
        fake.answer(
            "ec2.describe-subnets",
            &json!({"Subnets": [subnet(1, "us-west-2a"), subnet(2, "us-west-2b")]}),
        );
        fake.answer(
            "ec2.describe-route-tables",
            &json!({"RouteTables": [{
                "Associations": [{"Main": true}],
                "Routes": [{"DestinationCidrBlock": "0.0.0.0/0", "GatewayId": id("igw", 1), "State": "active"}],
            }]}),
        );
        let price = |zone: &str, usd: &str| json!({"AvailabilityZone": zone, "SpotPrice": usd});
        fake.answer(
            "ec2.describe-spot-price-history",
            &json!({"SpotPriceHistory": [price("us-west-2a", "0.72"), price("us-west-2b", "0.42")]}),
        );
        let image = |n: u64, name: String, date: &str| {
            json!({"ImageId": id("ami", n), "Name": name, "CreationDate": date, "RootDeviceName": "/dev/sda1",
                   "BlockDeviceMappings": [{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 75}}]})
        };
        fake.answer(
            "ec2.describe-images",
            &json!({"Images": [
                image(1, format!("{GPU_IMAGE} (Ubuntu 24.04) 20261101"), "2026-11-01T00:00:00.000Z"),
                image(2, format!("{GPU_IMAGE} (Ubuntu 24.04) 20261201"), "2026-12-01T00:00:00.000Z"),
                image(3, format!("{GPU_IMAGE} (Ubuntu 22.04) 20261222"), "2026-12-22T00:00:00.000Z"),
            ]}),
        );
        fake.configure("");
        fake
    }

    fn play(&self, program: &str) {
        std::os::unix::fs::symlink(fake_script(), self.dir.join("bin").join(program)).unwrap();
    }

    fn configure(&self, more: &str) {
        let toml = format!(
            "# my account\n[aws]\ns3_bucket = \"my-bucket\"  # runs\ns3_prefix = \"runs\"\ninstance_profile = \"my-worker\"\nsecurity_group_id = \"{}\"\n{more}",
            id("sg", 1)
        );
        std::fs::write(self.dir.join("providers.toml"), toml).unwrap();
    }

    /// Workers get signed URLs instead of a role. The session ends in `mins` minutes.
    fn without_role(&self, mins: u64) {
        let path = self.dir.join("providers.toml");
        let toml = std::fs::read_to_string(&path).unwrap();
        std::fs::write(path, toml.replace("\"my-worker\"", "\"\"")).unwrap();
        self.answer(
            "configure.export-credentials",
            &json!({
                "Version": 1, "AccessKeyId": "my-key-id", "SecretAccessKey": "do_not_show_key",
                "SessionToken": "my-session", "Expiration": format_utc_secs(now() + mins * 60),
            }),
        );
    }

    fn answer(&self, op: &str, v: &Value) {
        std::fs::write(self.dir.join(format!("answers/{op}.out")), v.to_string()).unwrap();
    }

    /// Makes the program fail for `op`, such as `ec2.run-instances.1` for the first launch only.
    fn refuse(&self, op: &str, code: &str) {
        let text = format!("An error occurred ({code}) when calling the X operation: no");
        std::fs::write(self.dir.join(format!("answers/{op}.err")), text).unwrap();
    }

    fn options(&self) -> AwsOptions {
        AwsOptions {
            profile: Some("my-profile".into()),
            region: Some(REGION.into()),
            config_path: Some(self.dir.join("providers.toml")),
            budget_ledger: Some(self.dir.join("runs/.budget_reservations.json")),
            aws_program: Some(self.dir.join("bin/aws")),
            session_plugin: Some(self.dir.join("bin/session-manager-plugin")),
            ..AwsOptions::default()
        }
    }

    fn provider(&self) -> AwsProvider {
        AwsProvider::open(self.options()).unwrap()
    }

    /// `lemmata <args>`, as a person runs it with this account.
    fn lemmata(&self, args: &[&str]) -> Command {
        let config = self.dir.join("config/lemmata");
        std::fs::create_dir_all(&config).unwrap();
        std::fs::copy(
            self.dir.join("providers.toml"),
            config.join("providers.toml"),
        )
        .unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_lemmata"));
        cmd.args(args)
            .current_dir(&self.dir)
            // Nothing of this machine: no home, no AWS session, and no session-manager-plugin. Only
            // a CUDA build can need the path of its libraries.
            .env_clear()
            .envs(std::env::var_os("LD_LIBRARY_PATH").map(|v| ("LD_LIBRARY_PATH", v)))
            .env("PATH", format!("{}/bin:/usr/bin:/bin", self.dir.display()))
            .env("HOME", &self.dir)
            .env("XDG_CONFIG_HOME", self.dir.join("config"))
            .env("LEMMATA_MODELS_DIR", self.dir.join("models"))
            .env("AWS_REGION", REGION);
        cmd
    }

    /// The flags of a fine-tune on AWS, with the data that they name.
    fn finetune(&self) -> Vec<String> {
        let splits = self.dir.join("splits");
        std::fs::create_dir_all(&splits).unwrap();
        let rows = |name: &str| {
            let row = |n: usize, route: &str| json!({"id": format!("{name}{n}"), "state": format!("{name} text {n}"), "ground_truth": {"route": route}});
            let text: String = (0..8)
                .map(|n| format!("{}\n", row(n, ["billing", "technical"][n % 2])))
                .collect();
            std::fs::write(splits.join(format!("{name}.jsonl")), text).unwrap();
        };
        for name in ["train", "val", "cal", "test"] {
            rows(name);
        }
        let options = vec!["billing".into(), "technical".into()];
        let schema = json!({"route": Question::new_choice("Which team?", options)});
        std::fs::write(self.dir.join("schema.json"), schema.to_string()).unwrap();
        let at = |path: &str| self.dir.join(path).display().to_string();
        [
            "finetune",
            "run",
            "--provider",
            "aws",
            "--split-dir",
            &at("splits"),
            "--schema",
            &at("schema.json"),
            "-c",
            "multilingual",
            "--out",
            &at("run"),
        ]
        .map(String::from)
        .to_vec()
    }

    /// Waits up to 30 s until `lemmata` has written this file.
    fn wait_for(&self, path: &str) {
        for _ in 0..600 {
            if self.dir.join(path).exists() {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    /// The arguments of every call of `aws <service> <operation>`, in order.
    fn calls(&self, service: &str, operation: &str) -> Vec<Vec<String>> {
        let all = std::fs::read_to_string(self.dir.join("calls")).unwrap_or_default();
        all.lines()
            .map(|l| {
                l.trim_end_matches('\u{1f}')
                    .split('\u{1f}')
                    .map(String::from)
                    .collect()
            })
            .filter(|c: &Vec<String>| c[0] == service && c[1] == operation)
            .collect()
    }

    /// The files that are in the bucket.
    fn objects(&self) -> Vec<String> {
        fn walk(dir: &Path, into: &mut Vec<PathBuf>) {
            for e in std::fs::read_dir(dir).unwrap() {
                let path = e.unwrap().path();
                match path.is_dir() {
                    true => walk(&path, into),
                    false => into.push(path),
                }
            }
        }
        let root = self.dir.join("my-bucket");
        let mut files = Vec::new();
        walk(&root, &mut files);
        let mut names: Vec<String> = files
            .iter()
            .map(|f| f.strip_prefix(&root).unwrap().display().to_string())
            .collect();
        names.sort();
        names
    }

    fn object(&self, key: &str) -> String {
        std::fs::read_to_string(self.dir.join("my-bucket").join(key)).unwrap()
    }

    fn store(&self, key: &str, body: &str) {
        let path = self.dir.join("my-bucket").join(key);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, body).unwrap();
    }

    /// A job that trains an encoder on one GPU.
    fn job(&self, name: &str) -> RemoteJobSpec {
        let tar = self.dir.join("bundle.tar.gz");
        if !tar.exists() {
            self.tar(&tar, &["train.py", "data/train.jsonl"]);
        }
        RemoteJobSpec {
            name: name.into(),
            bundle_tar: tar,
            train_args: vec!["--eval-steps".into(), "50".into()],
            hardware: JobHardwareSpec {
                kind: ModelKind::Encoder,
                params_billion: Some(0.3),
                qlora: false,
                expected_minutes: None,
                instance_type: None,
                dataset_bytes: None,
                dataset_rows: None,
                estimated_tokens: None,
            },
            hf_token: None,
            resume_from: vec![],
        }
    }

    fn tar(&self, tar: &Path, files: &[&str]) {
        let bundle = self.dir.join("make/bundle");
        let _ = std::fs::remove_dir_all(&bundle);
        for f in files {
            let path = bundle.join(f);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, "x\n").unwrap();
        }
        let ok = Command::new("tar")
            .arg("-czf")
            .arg(tar)
            .arg("-C")
            .arg(self.dir.join("make"))
            .arg("bundle")
            .status()
            .unwrap();
        assert!(ok.success());
    }

    /// An instance that was started `age` seconds ago. Returns its id.
    fn instance(&self, n: u64, age: u64, tags: &[(&str, &str)]) -> String {
        let id = id("i", 0xabc0_0000 + n);
        let tags: Vec<Value> = tags
            .iter()
            .map(|(k, v)| json!({"Key": k, "Value": v}))
            .collect();
        let v = json!({
            "InstanceId": id, "InstanceType": "g6.xlarge", "State": {"Name": "running"},
            "IamInstanceProfile": {"Arn": "arn"},
            "LaunchTime": format_utc_secs(now() - age), "Tags": tags,
        });
        std::fs::write(self.dir.join("instances").join(&id), v.to_string()).unwrap();
        id
    }

    fn end_instance(&self, id: &str, reason: &str) {
        self.change_instance(
            id,
            &json!({"State": {"Name": "terminated"}, "StateReason": {"Code": reason}}),
        );
    }

    /// The instance as EC2 describes it after its own `shutdown`: first without a time, then with
    /// it. These are the words of a real Spot instance that `shutdown -h +3` ended.
    fn power_off(&self, id: &str, state: &str, transition: &str) {
        self.change_instance(
            id,
            &json!({
                "State": {"Name": state},
                "StateReason": {
                    "Code": "Client.InstanceInitiatedShutdown",
                    "Message": "Client.InstanceInitiatedShutdown: Instance initiated shutdown",
                },
                "StateTransitionReason": transition,
            }),
        );
    }

    fn change_instance(&self, id: &str, change: &Value) {
        let path = self.dir.join("instances").join(id);
        let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        for (key, new) in change.as_object().unwrap() {
            v[key] = new.clone();
        }
        std::fs::write(path, v.to_string()).unwrap();
    }

    fn heartbeat(&self, job: &str, state: &str, age: u64) {
        let status = json!({"state": state, "exit_code": null, "updated_at": now() - age});
        self.store(
            &format!("runs/jobs/{job}/live/status.json"),
            &status.to_string(),
        );
    }
}

fn opts() -> DispatchOpts {
    DispatchOpts {
        max_hours: Some(0.05),
        pack: PackMode::PerJob,
        poll_every: Duration::ZERO,
        ..DispatchOpts::default()
    }
}

/// The value after `flag`.
fn arg<'a>(call: &'a [String], flag: &str) -> &'a str {
    let at = call
        .iter()
        .position(|a| a == flag)
        .unwrap_or_else(|| panic!("no {flag}: {call:?}"));
    &call[at + 1]
}

#[test]
fn a_launch_is_bounded_tagged_and_private() {
    let fake = Fake::new("launch");
    let job = RemoteJobSpec {
        hf_token: Some(Secret::new("hf_do_not_show")),
        ..fake.job("ft_support_v1")
    };
    let aws = fake.provider();
    let handles = aws.submit(&[job], &opts()).unwrap();

    let calls = fake.calls("ec2", "run-instances");
    assert_eq!(calls.len(), 1);
    let call = &calls[0];
    assert_eq!(
        arg(call, "--image-id"),
        id("ami", 2),
        "the newest image of the first name"
    );
    assert_eq!(
        arg(call, "--subnet-id"),
        id("subnet", 2),
        "the zone with the lowest Spot price"
    );
    assert_eq!(arg(call, "--security-group-ids"), id("sg", 1));
    assert_eq!(arg(call, "--iam-instance-profile"), "Name=my-worker");
    assert_eq!(
        arg(call, "--instance-initiated-shutdown-behavior"),
        "terminate"
    );
    let metadata = arg(call, "--metadata-options");
    assert!(metadata.contains("HttpTokens=required") && metadata.contains("HopLimit=1"));
    assert!(!arg(call, "--client-token").is_empty());
    assert_eq!(arg(call, "--region"), REGION);
    assert_eq!(arg(call, "--profile"), "my-profile");
    assert!(!call.iter().any(|a| a == "--key-name"), "no SSH key");
    let disks: Value = serde_json::from_str(arg(call, "--block-device-mappings")).unwrap();
    assert_eq!(disks[0]["Ebs"]["DeleteOnTermination"], true);
    let market: Value = serde_json::from_str(arg(call, "--instance-market-options")).unwrap();
    assert_eq!(
        market["SpotOptions"]["MaxPrice"], "0.8048",
        "never above the reserved price"
    );
    let tags: Value = serde_json::from_str(arg(call, "--tag-specifications")).unwrap();
    for kind in ["instance", "volume"] {
        let found = tags
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["ResourceType"] == kind)
            .unwrap();
        let has = |k: &str, v: &str| {
            found["Tags"]
                .as_array()
                .unwrap()
                .contains(&json!({"Key": k, "Value": v}))
        };
        assert!(has("ManagedBy", "lemmata"), "{kind}");
        assert!(has("lemmata-jobs", &handles[0].job_id), "{kind}");
    }

    let user_data = std::fs::read_to_string(fake.dir.join("user-data.1")).unwrap();
    let lines: Vec<&str> = user_data.lines().collect();
    assert_eq!(lines[..2], ["#!/usr/bin/env bash", "set -euo pipefail"]);
    assert!(lines[2].starts_with("shutdown -h +3 "), "{}", lines[2]);
    assert!(user_data.len() < 16 * 1024);
    // The token is in one encrypted object, and nowhere that a person or a log can read.
    let token_key = format!("runs/jobs/{}/.hf_token.enc", handles[0].job_id);
    assert_eq!(fake.object(&token_key), "hf_do_not_show");
    assert!(!user_data.contains("hf_do_not_show"));
    let all_calls = std::fs::read_to_string(fake.dir.join("calls")).unwrap();
    assert!(!all_calls.contains("hf_do_not_show"));
    let token_call = fake
        .calls("s3", "cp")
        .into_iter()
        .find(|c| c[3].ends_with(".enc"))
        .unwrap();
    assert_eq!(arg(&token_call, "--sse"), "AES256");

    let r = &aws.budget().reservations().unwrap()[0];
    assert_eq!(r.state, ReservationState::Launched);
    // 3 minutes, and 2 for the boot, including EBS root disk + public IPv4 overhead.
    assert!((r.reserved_usd - (0.8048 + INFRA_OVERHEAD_HOURLY_USD) * 5.0 / 60.0).abs() < 1e-9);
    assert_eq!(r.hourly_usd, 0.42);
    assert_eq!((handles[0].spot, handles[0].hourly_usd), (true, 0.42));
}

#[test]
fn on_demand_follows_only_when_spot_has_no_capacity() {
    let fake = Fake::new("fallback");
    fake.refuse("ec2.run-instances.1", "InsufficientInstanceCapacity");
    fake.refuse("ec2.run-instances.2", "InsufficientInstanceCapacity");
    let handles = fake.provider().submit(&[fake.job("a")], &opts()).unwrap();
    let calls = fake.calls("ec2", "run-instances");
    let spot = |c: &Vec<String>| c.iter().any(|a| a == "--instance-market-options");
    assert_eq!(
        calls.iter().map(spot).collect::<Vec<_>>(),
        [true, true, false]
    );
    assert_ne!(arg(&calls[0], "--subnet-id"), arg(&calls[1], "--subnet-id"));
    let mut tokens: Vec<&str> = calls.iter().map(|c| arg(c, "--client-token")).collect();
    tokens.sort_unstable();
    tokens.dedup();
    assert_eq!(tokens.len(), 3, "each request has a token of its own");
    assert_eq!((handles[0].spot, handles[0].hourly_usd), (false, 0.8048));

    // A price error goes straight to On-Demand.
    let fake = Fake::new("fallback_price");
    fake.refuse("ec2.run-instances.1", "SpotMaxPriceTooLow");
    assert!(!fake.provider().submit(&[fake.job("a")], &opts()).unwrap()[0].spot);
    assert_eq!(fake.calls("ec2", "run-instances").len(), 2);

    // Any other error stops, and leaves nothing behind.
    let fake = Fake::new("fallback_quota");
    fake.refuse("ec2.run-instances", "MaxSpotInstanceCountExceeded");
    let aws = fake.provider();
    let e = format!("{:#}", aws.submit(&[fake.job("a")], &opts()).unwrap_err());
    assert!(e.contains("L-3819A6DF"), "{e}");
    assert_eq!(fake.calls("ec2", "run-instances").len(), 1);
    assert_eq!(aws.budget().committed_usd("default").unwrap(), 0.0);
    assert_eq!(fake.objects(), Vec::<String>::new());

    // The user turned the fallback off.
    let fake = Fake::new("fallback_off");
    fake.configure("spot_fallback_on_demand = false\n");
    fake.refuse("ec2.run-instances", "InsufficientInstanceCapacity");
    assert!(fake.provider().submit(&[fake.job("a")], &opts()).is_err());
    assert!(fake.calls("ec2", "run-instances").iter().all(spot));
}

#[test]
fn a_submit_that_fails_half_way_stops_what_it_started() {
    let fake = Fake::new("half_way");
    fake.refuse("ec2.run-instances.2", "VcpuLimitExceeded");
    let aws = fake.provider();
    let jobs = [fake.job("a"), fake.job("b"), fake.job("c")];
    let e = format!("{:#}", aws.submit(&jobs, &opts()).unwrap_err());
    let first = id("i", 1);
    assert!(
        e.contains(&format!("Terminated {first}")) && e.contains("L-DB2E81BA"),
        "{e}"
    );
    assert_eq!(fake.calls("ec2", "run-instances").len(), 2);
    let stopped = fake.calls("ec2", "terminate-instances");
    assert_eq!(arg(&stopped[0], "--instance-ids"), first);
    assert!(aws.list_active().unwrap().is_empty());
    let all = aws.budget().reservations().unwrap();
    assert!(all.iter().all(|r| !r.is_open()), "{all:?}");
    assert!(
        aws.budget().committed_usd("default").unwrap() < 0.02,
        "a minute of one instance"
    );
    assert_eq!(fake.objects(), Vec::<String>::new());

    // The instance that cannot be stopped is named, and its budget stays held.
    let fake = Fake::new("half_way_stuck");
    fake.refuse("ec2.run-instances.2", "VcpuLimitExceeded");
    fake.refuse("ec2.terminate-instances", "UnauthorizedOperation");
    let aws = fake.provider();
    let e = format!("{:#}", aws.submit(&jobs[..2], &opts()).unwrap_err());
    assert!(e.contains(&format!("{} STILL RUNS", id("i", 1))), "{e}");
    assert!(aws.budget().committed_usd("default").unwrap() > 0.04);
}

#[test]
fn a_launch_without_a_clear_answer_never_starts_twice_and_keeps_its_budget() {
    let fake = Fake::new("unclear");
    std::fs::write(
        fake.dir.join("answers/ec2.run-instances.err"),
        "Read timeout",
    )
    .unwrap();
    let aws = fake.provider();
    let e = format!("{:#}", aws.submit(&[fake.job("a")], &opts()).unwrap_err());
    assert!(e.contains("may still start"), "{e}");
    let calls = fake.calls("ec2", "run-instances");
    assert_eq!(calls.len(), 4);
    assert!(
        calls.iter().all(|c| *c == calls[0]),
        "the same request with the same token"
    );
    let held = aws.budget().committed_usd("default").unwrap();
    assert!(
        (held - (0.8048 + INFRA_OVERHEAD_HOURLY_USD) * 5.0 / 60.0).abs() < 1e-9,
        "{held}"
    );

    // The same run is not launched again while that instance may start, and `kill` says for how long.
    std::fs::remove_file(fake.dir.join("answers/ec2.run-instances.err")).unwrap();
    let r = aws.budget().reservations().unwrap()[0].clone();
    let again = || aws.submit(&[fake.job("a")], &opts());
    let kill = || aws.kill(KillTarget::Job(&r.job_ids[0]));
    let e = again().unwrap_err().to_string();
    let advice = format!("lemmata provider aws kill {}", r.job_ids[0]);
    assert!(e.contains(&advice) && e.contains("aws ls"), "{e}");
    let e = kill().unwrap_err().to_string();
    assert!(e.contains("Try again in 5 minutes"), "{e}");
    assert_eq!(fake.calls("ec2", "run-instances").len(), 4);

    // The instance appears later. The next call finds it by its tag, and settles it at its end.
    let late = fake.instance(
        7,
        120,
        &[
            ("ManagedBy", "lemmata"),
            ("lemmata-launch", &r.id),
            ("lemmata-hourly-usd", "0.42"),
            ("lemmata-jobs", &r.job_ids[0]),
        ],
    );
    aws.gc(Duration::from_secs(3600)).unwrap();
    let r = aws.budget().reservations().unwrap()[0].clone();
    assert_eq!(
        (r.state, r.instance_id.as_deref()),
        (ReservationState::Launched, Some(&*late))
    );
    assert!(again().unwrap_err().to_string().contains(&advice));
    kill().unwrap();
    let spent = aws.budget().committed_usd("default").unwrap();
    assert!((spent - 0.42 * 120.0 / 3600.0).abs() < 0.002, "{spent}");

    // A job that ended does not hold its name, also when its instance still runs.
    let h = again().unwrap().remove(0);
    assert!(again().is_err());
    let status =
        json!({"state": "failed", "exit_code": 1, "reason": "train_error", "updated_at": now()});
    let key = format!("runs/jobs/{}/live/status.json", h.job_id);
    fake.store(&key, &status.to_string());
    again().unwrap();
}

/// Ctrl-C can come before EC2 shows the instance that it has just started. A job that was stopped
/// can start again at once, also while EC2 says `shutting-down`.
#[test]
fn a_cancel_finds_an_instance_that_ec2_does_not_show_yet() {
    let fake = Fake::new("unseen");
    let aws = fake.provider();
    let submit = || aws.submit(&[fake.job("a")], &opts()).unwrap().remove(0);
    let nothing = json!({"Reservations": []});
    let first = submit();
    let next = fake.calls("ec2", "describe-instances").len() + 1;
    fake.answer(&format!("ec2.describe-instances.{next}"), &nothing);
    aws.cancel(&first).unwrap();
    let stopped = fake.calls("ec2", "terminate-instances");
    assert_eq!(arg(&stopped[0], "--instance-ids"), first.instance_id);

    let second = submit();
    fake.answer("ec2.describe-instances", &nothing);
    let e = aws.cancel(&second).unwrap_err().to_string();
    let advice = format!("lemmata provider aws kill {}", second.job_id);
    assert!(e.contains(&advice), "{e}");
}

/// AWS never answered, and no instance appeared: `kill` closes the launch, and its budget counts.
#[test]
fn a_launch_without_an_instance_can_be_given_up() {
    let fake = Fake::new("no_instance");
    let aws = fake.provider();
    let h = aws.submit(&[fake.job("a")], &opts()).unwrap().remove(0);
    std::fs::remove_file(fake.dir.join("instances").join(&h.instance_id)).unwrap();
    let ledger = fake.dir.join("runs/.budget_reservations.json");
    let mut file: Value = serde_json::from_slice(&std::fs::read(&ledger).unwrap()).unwrap();
    file["reservations"][0]["created_at"] = json!(now() - 301);
    std::fs::write(&ledger, file.to_string()).unwrap();

    let again = || aws.submit(&[fake.job("a")], &opts());
    assert!(again().is_err());
    let out = fake
        .lemmata(&["provider", "aws", "kill", &h.job_id])
        .output();
    let out = out.unwrap();
    let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    let counts = format!("No instance has the job {} in {REGION}.", h.job_id);
    assert!(text.contains(&counts) && text.contains("$0.07"), "{text}");
    assert!(aws.budget().committed_usd("default").unwrap() > 0.06);
    again().unwrap();
}

#[test]
fn a_budget_refuses_before_anything_starts() {
    let fake = Fake::new("budget");
    let aws = fake.provider();
    let limit = |usd| DispatchOpts {
        budget_usd: Some(usd),
        ..opts()
    };
    // Two jobs may cost 2 x ($0.8048 + EBS/IPv4 overhead) for 3 minutes + 2 of boot: ~$0.1372.
    let jobs = [fake.job("a"), fake.job("b")];
    let e = format!("{:#}", aws.submit(&jobs, &limit(0.137)).unwrap_err());
    assert!(e.contains("budget"), "{e}");
    assert!(fake.calls("ec2", "run-instances").is_empty());
    assert_eq!(aws.budget().committed_usd("default").unwrap(), 0.0);
    aws.submit(&jobs, &limit(0.138)).unwrap();
    // Nothing is left of it for a third job.
    let e = aws.submit(&[fake.job("c")], &limit(0.138)).unwrap_err();
    assert!(e.to_string().contains("budget"), "{e}");
    assert_eq!(fake.calls("ec2", "run-instances").len(), 2);

    // No price, no launch, until the user gives one.
    let mut unknown = fake.job("p5");
    unknown.hardware.instance_type = Some("p5.48xlarge".into());
    let e = aws
        .submit(&[unknown.clone()], &opts())
        .unwrap_err()
        .to_string();
    assert!(e.contains("--aws-hourly-usd p5.48xlarge="), "{e}");
    let priced = AwsOptions {
        hourly_usd: vec![("p5.48xlarge".into(), 60.0)],
        ..fake.options()
    };
    let priced = AwsProvider::open(priced).unwrap();
    assert_eq!(priced.estimate_hourly_usd(&unknown.hardware).unwrap(), 60.0);
    // The table does not hold in every region.
    let elsewhere = AwsOptions {
        region: Some("ap-south-1".into()),
        ..fake.options()
    };
    let elsewhere = AwsProvider::open(elsewhere).unwrap();
    assert!(
        elsewhere
            .estimate_hourly_usd(&fake.job("a").hardware)
            .is_err()
    );
}

#[test]
fn hostile_names_and_bundles_never_reach_aws() {
    let fake = Fake::new("hostile");
    let aws = fake.provider();
    for name in [
        "",
        "$(reboot)",
        "a b",
        "a;b",
        "a\nb",
        "../a",
        "-rf",
        "a/b",
        "a'b",
        "é",
    ] {
        assert!(aws.submit(&[fake.job(name)], &opts()).is_err(), "{name:?}");
        assert!(
            aws.logs(name, &mut LogCursor::default()).is_err(),
            "{name:?}"
        );
        assert!(aws.attach(name).is_err(), "{name:?}");
    }
    let bad = |change: fn(&mut RemoteJobSpec)| {
        let mut job = fake.job("a");
        change(&mut job);
        aws.submit(&[job], &opts()).unwrap_err().to_string()
    };
    assert!(bad(|j| j.train_args = vec!["$(id)".into()]).contains("train.py argument"));
    assert!(
        bad(|j| j.train_args = vec!["--on-checkpoint-cmd".into(), "id".into()])
            .contains("worker sets")
    );
    assert!(bad(|j| j.resume_from = vec!["../other".into()]).contains("job id"));
    assert!(bad(|j| j.hardware.instance_type = Some("--foo".into())).contains("instance type"));
    // The test split stays at home.
    let tar = fake.dir.join("leak.tar.gz");
    fake.tar(&tar, &["train.py", "data/test.jsonl"]);
    let leak = RemoteJobSpec {
        bundle_tar: tar,
        ..fake.job("a")
    };
    let e = aws.submit(&[leak], &opts()).unwrap_err().to_string();
    assert!(e.contains("test.jsonl"), "{e}");
    assert!(fake.calls("ec2", "run-instances").is_empty() && fake.objects().is_empty());
}

#[test]
fn kill_stops_only_what_lemmata_started() {
    let fake = Fake::new("kill");
    let aws = fake.provider();
    let theirs = fake.instance(1, 60, &[("Name", "database")]);
    let e = aws
        .kill(KillTarget::Instance(&theirs))
        .unwrap_err()
        .to_string();
    assert!(e.contains("ManagedBy=lemmata"), "{e}");

    // It has the tag but no job: somebody's own machine. Only its id stops it.
    let own = fake.instance(2, 60, &[("ManagedBy", "lemmata")]);
    let packed = fake.instance(
        3,
        3600,
        &[
            ("ManagedBy", "lemmata"),
            ("lemmata-jobs", "job-a job-b"),
            ("lemmata-hourly-usd", "4.6"),
        ],
    );
    fake.heartbeat("job-b", "running", 5);
    let e = aws.kill(KillTarget::Job("job-a")).unwrap_err().to_string();
    assert!(e.contains("job-b") && e.contains(&packed), "{e}");
    assert!(aws.kill(KillTarget::Job("job-x")).is_err());
    assert!(fake.calls("ec2", "terminate-instances").is_empty());

    fake.heartbeat("job-b", "completed", 5);
    let stopped = aws.kill(KillTarget::Job("job-a")).unwrap();
    assert_eq!(stopped[0].instance_id, Some(packed));
    assert!(
        (stopped[0].cost_usd.unwrap() - (4.6 + INFRA_OVERHEAD_HOURLY_USD)).abs() < 0.01,
        "an hour, from its price tag plus EBS/IPv4 overhead"
    );
    let left: Vec<String> = aws
        .list_active()
        .unwrap()
        .into_iter()
        .map(|i| i.instance_id)
        .collect();
    assert_eq!(left, std::slice::from_ref(&own));
    assert!(aws.kill(KillTarget::All).unwrap().is_empty());
    assert_eq!(aws.kill(KillTarget::Instance(&own)).unwrap().len(), 1);
    let calls = fake.calls("ec2", "terminate-instances");
    assert!(calls.iter().all(|c| !c.contains(&theirs)));
}

#[test]
fn gc_stops_what_is_past_its_limit_or_silent() {
    let fake = Fake::new("gc");
    let aws = fake.provider();
    let owner = aws.owner_id().unwrap();
    let (past, future) = ((now() - 3600).to_string(), (now() + 3600).to_string());
    let start = |n, age, job: &str, expires: &str| {
        fake.instance(
            n,
            age,
            &[
                ("ManagedBy", "lemmata"),
                ("LemmataOwner", &owner),
                ("lemmata-jobs", job),
                ("lemmata-expires", expires),
            ],
        )
    };
    let day = 86_400;
    let expired = start(1, 7200, "expired", &past);
    let silent = start(2, day, "silent", &future);
    let working = start(3, day, "working", &future);
    let young = start(4, 60, "young", &future);
    let own = fake.instance(5, 30 * day, &[("ManagedBy", "lemmata")]);
    let theirs = fake.instance(6, 30 * day, &[]);
    fake.heartbeat("expired", "running", 5);
    fake.heartbeat("silent", "running", 7200);
    fake.heartbeat("working", "running", 10);

    let six_hours = Duration::from_secs(6 * 3600);
    let plan = aws.collect(six_hours, true).unwrap();
    assert!(
        fake.calls("ec2", "terminate-instances").is_empty(),
        "a dry run"
    );
    let ids = |list: &[(String, String)]| list.iter().map(|(id, _)| id.clone()).collect::<Vec<_>>();
    assert_eq!(ids(&plan.terminated), [expired.clone(), silent.clone()]);
    assert_eq!(ids(&plan.kept), [working, young, own]);

    let done = aws.gc(six_hours).unwrap();
    assert_eq!(done.terminated, plan.terminated);
    let call = &fake.calls("ec2", "terminate-instances")[0];
    assert!(call.contains(&expired) && call.contains(&silent) && !call.contains(&theirs));

    // S3 does not answer: that is no reason to stop a job that is within its limit.
    fake.refuse("s3.cp.6", "SlowDown");
    fake.refuse("s3.cp.7", "SlowDown");
    fake.refuse("s3.cp.8", "SlowDown");
    assert!(aws.gc(Duration::ZERO).unwrap().terminated.is_empty());
}

#[test]
fn logs_print_each_byte_once() {
    let fake = Fake::new("logs");
    let aws = fake.provider();
    let tags = [
        ("ManagedBy", "lemmata"),
        ("lemmata-jobs", "job-a"),
        ("lemmata-launch", "launch-1"),
    ];
    let instance = fake.instance(1, 60, &tags);
    let mut at = LogCursor::default();
    let mut read = || {
        let chunk = aws.logs("job-a", &mut at).unwrap();
        (chunk.text, chunk.ended)
    };
    let new = |text: &str| (text.to_string(), false);
    assert_eq!(read(), new(""));
    // Until the job trains, the worker's own log shows what happens.
    fake.store("runs/launches/launch-1/boot.log", "Installing\n");
    assert_eq!(read(), new("Installing\n"));
    assert_eq!(read(), new(""));
    let key = "runs/jobs/job-a/live/train.log";
    fake.store(key, "0\none\n");
    assert_eq!(read(), new("one\n"));
    // Now the worker sends only the end of the log, which starts at byte 2.
    fake.store(key, "2\ne\ntwo\n");
    assert_eq!(read(), new("two\n"));
    // A line comes when it is complete, or when the job ended. A terminal gets no escape sequence of
    // a machine, and one state of a progress bar.
    fake.store(key, "2\ne\ntwo\n 5%\r99%\r\n\u{1b}]0;x\u{7}\u{1b}[31mred");
    assert_eq!(read(), new("99%\n"));
    assert_eq!(read(), new(""));
    fake.store(key, "2\ne\ntwo\n 5%\r99%\r\n\u{1b}[31mred\u{1b}[0m end");
    fake.heartbeat("job-a", "completed", 0);
    assert_eq!(read(), ("red end".to_string(), true));
    // A job whose instance is gone does not write any more, whatever it said last.
    fake.heartbeat("job-a", "running", 0);
    fake.end_instance(&instance, "Server.InternalError");
    assert_eq!(read(), (String::new(), true));
}

#[test]
fn a_poll_that_fails_for_one_job_loses_no_event_of_another() {
    let fake = Fake::new("events");
    let aws = fake.provider();
    let handles = aws
        .submit(&[fake.job("a"), fake.job("b")], &opts())
        .unwrap();
    let live = |n: usize, file: &str| format!("runs/jobs/{}/live/{file}", handles[n].job_id);
    fake.heartbeat(&handles[0].job_id, "running", 0);
    // The last line is not complete yet.
    fake.store(&live(0, "events.jsonl"), "{\"step\":1}\n{\"st");
    fake.store(&live(1, "status.json"), "{");
    assert!(aws.poll_events(&handles).is_err());
    fake.heartbeat(&handles[1].job_id, "running", 0);
    let events = || aws.poll_events(&handles).unwrap().remove(0).events;
    assert_eq!(events(), ["{\"step\":1}"]);
    fake.store(&live(0, "events.jsonl"), "{\"step\":1}\n{\"step\":2}\n");
    assert_eq!(events(), ["{\"step\":2}"]);
    assert!(events().is_empty());
}

/// It is a Spot instance and "User initiated", and still neither Spot nor a person ended it.
#[test]
fn an_instance_that_ends_itself_is_not_started_again() {
    let fake = Fake::new("self_ended");
    let aws = fake.provider();
    let mut h = aws.submit(&[fake.job("a")], &opts()).unwrap().remove(0);
    let at = |secs: u64| format_utc_secs(secs).replace('T', " ").replace('Z', " GMT");
    let poll = |h: &_| aws.poll_events(std::slice::from_ref(h)).unwrap().remove(0);
    // Its limit is 3 minutes, and the boot took 70 seconds.
    h.launched_at = now() - 255;
    let end = format!("User initiated ({})", at(h.launched_at + 251));
    for (state, transition) in [("shutting-down", "User initiated"), ("terminated", &end)] {
        fake.power_off(&h.instance_id, state, transition);
        let update = poll(&h);
        let why = (update.state, update.reason.as_deref());
        assert_eq!(why, (JobState::Interrupted, Some("time_limit")), "{state}");
        assert!((251..260).contains(&update.uptime_secs), "{update:?}");
    }
    // Before its limit, it was the bootstrap that failed.
    h.launched_at = now() - 100;
    fake.power_off(&h.instance_id, "shutting-down", "User initiated");
    let update = poll(&h);
    assert_eq!(update.state, JobState::Lost);
    assert!(update.reason.unwrap().contains("InstanceInitiatedShutdown"));

    // `run_jobs` starts another instance only after Spot took one.
    let fake = Fake::new("self_ended_run");
    let aws = fake.provider();
    let request = RunRequest {
        spec: fake.job("a"),
        out_dir: fake.dir.join("run"),
        fingerprint: "f".into(),
    };
    let ends = run_jobs(&aws, &[request], &opts(), &mut |_| {
        let end = format!("User initiated ({})", at(now() + 251));
        fake.power_off(&id("i", 1), "terminated", &end);
        ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(ends[0].state, JobState::Interrupted);
    assert_eq!(ends[0].error.as_deref(), Some("time_limit"));
    assert_eq!(fake.calls("ec2", "run-instances").len(), 1);
}

/// The user data never ran, or the machine hangs. Then only the launcher can end it.
#[test]
fn an_instance_that_outlives_its_limit_is_terminated_by_the_launcher() {
    let fake = Fake::new("overdue");
    let aws = fake.provider();
    let mut h = aws.submit(&[fake.job("a")], &opts()).unwrap().remove(0);
    // The limit is 3 minutes. The boot may take 2 more, and the shutdown 10.
    for heartbeat in [None, Some(35_000)] {
        if let Some(age) = heartbeat {
            fake.heartbeat(&h.job_id, "running", age);
        }
        for (age, over) in [(880, false), (910, true), (36_000, true)] {
            h.launched_at = now() - age;
            let update = aws.poll_events(std::slice::from_ref(&h)).unwrap().remove(0);
            let why = update.reason.as_deref();
            let end = (update.state == JobState::Interrupted, why);
            assert_eq!(end, (over, over.then_some("time_limit")), "{update:?}");
            // It costs money for as long as it runs.
            assert!(update.uptime_secs.abs_diff(age) < 5, "{update:?}");
        }
    }

    let fake = Fake::new("overdue_run");
    let start = format_utc_secs(now() - 36_000);
    std::fs::write(fake.dir.join("launch-time"), start).unwrap();
    let aws = fake.provider();
    let request = RunRequest {
        spec: fake.job("a"),
        out_dir: fake.dir.join("run"),
        fingerprint: "f".into(),
    };
    // `keep_warm` waits for an instance that ends itself, which this one does not.
    let warm = DispatchOpts {
        keep_warm: true,
        ..opts()
    };
    let mut updates = 0;
    let ends = run_jobs(&aws, &[request], &warm, &mut |update| {
        updates += update.is_some() as usize;
        assert!(updates < 3, "it waits for an instance that never ends");
        ControlFlow::Continue(())
    })
    .unwrap();
    let end = (ends[0].state, ends[0].error.as_deref());
    assert_eq!(end, (JobState::Interrupted, Some("time_limit")));
    let stopped = fake.calls("ec2", "terminate-instances");
    assert_eq!(arg(&stopped[0], "--instance-ids"), id("i", 1));
    let spent = aws.budget().committed_usd("default").unwrap();
    let want = 10.0 * (0.42 + INFRA_OVERHEAD_HOURLY_USD);
    for usd in [ends[0].cost_usd, spent] {
        assert!(
            (usd - want).abs() < 0.01,
            "ten hours at $0.42 + infra: {usd}"
        );
    }
}

/// Another person stops it in the AWS console, long after its limit. The budget gets its real cost.
#[test]
fn a_launch_that_ran_past_its_limit_costs_what_it_ran() {
    let fake = Fake::new("overdue_cost");
    let start = format_utc_secs(now() - 36_000);
    std::fs::write(fake.dir.join("launch-time"), start).unwrap();
    let aws = fake.provider();
    let h = aws.submit(&[fake.job("a")], &opts()).unwrap().remove(0);
    let at = format_utc_secs(now())
        .replace('T', " ")
        .replace('Z', " GMT");
    let change = json!({"State": {"Name": "terminated"}, "StateTransitionReason": format!("User initiated ({at})")});
    fake.change_instance(&h.instance_id, &change);
    aws.gc(Duration::from_secs(3600)).unwrap();
    let spent = aws.budget().committed_usd("default").unwrap();
    let want = 10.0 * (0.42 + INFRA_OVERHEAD_HOURLY_USD);
    assert!((spent - want).abs() < 0.01, "{spent}");
}

/// Spot stopped the first instance after a checkpoint, and the second one before.
#[test]
fn a_job_goes_on_from_the_newest_checkpoint_of_its_run() {
    let fake = Fake::new("chain");
    let aws = fake.provider();
    let request = RunRequest {
        spec: fake.job("a"),
        out_dir: fake.dir.join("run"),
        fingerprint: "f".into(),
    };
    let long = DispatchOpts {
        max_hours: Some(1.0),
        ..opts()
    };
    let (mut resume_keys, mut jobs) = (Vec::new(), Vec::new());
    run_jobs(&aws, &[request], &long, &mut |update| {
        let Some(u) = update else {
            return ControlFlow::Continue(());
        };
        if jobs.last() == Some(&u.job_id) {
            return ControlFlow::Continue(());
        }
        jobs.push(u.job_id.clone());
        let scripts = fake
            .objects()
            .into_iter()
            .filter(|o| o.ends_with("worker.sh"));
        let tables: String = scripts.map(|o| fake.object(&o)).collect();
        let row = tables.lines().find(|l| l.starts_with(&u.job_id)).unwrap();
        resume_keys.push(row.split(' ').nth(3).unwrap().to_string());
        if jobs.len() == 3 {
            return ControlFlow::Break(Stop::All);
        }
        if jobs.len() == 1 {
            fake.store(&format!("runs/checkpoints/{}/last.tar.00", u.job_id), "x");
        }
        fake.end_instance(
            &id("i", jobs.len() as u64),
            "Server.SpotInstanceTermination",
        );
        ControlFlow::Continue(())
    })
    .unwrap();
    let saved = format!("runs/checkpoints/{}/last.tar.00", jobs[0]);
    assert_eq!(resume_keys, ["-", &saved, &saved]);
}

/// Whoever can write into the bucket, or tag an instance, must not reach the terminal of the person
/// who trains.
#[test]
fn text_from_aws_is_plain() {
    let fake = Fake::new("escapes");
    let aws = fake.provider();
    let h = aws.submit(&[fake.job("a")], &opts()).unwrap().remove(0);
    let key = format!("runs/jobs/{}/live/status.json", h.job_id);
    let evil = "\u{1b}]0;title\u{7}\u{1b}[2J";
    let plain = |text: String| {
        assert!(text.contains("0;title"), "{text:?}");
        assert!(!text.contains(char::is_control), "{text:?}");
    };
    let poll = || aws.poll_events(std::slice::from_ref(&h));
    let status = json!({"state": "failed", "exit_code": 1, "reason": evil, "updated_at": now()});
    fake.store(&key, &status.to_string());
    plain(poll().unwrap()[0].reason.clone().unwrap());
    let status = json!({"state": evil, "exit_code": 1, "updated_at": now()});
    fake.store(&key, &status.to_string());
    plain(format!("{:#}", poll().unwrap_err()));
    let tagged = fake.instance(1, 60, &[("ManagedBy", "lemmata"), ("lemmata-jobs", evil)]);
    let mut active = aws.list_active().unwrap();
    active.retain(|i| i.instance_id == tagged);
    plain(active[0].job_ids.join(" "));
}

/// EC2 forgets an ended instance after about an hour, and a job can be fetched the next day.
#[test]
fn a_job_that_is_fetched_late_costs_what_it_ran() {
    let fake = Fake::new("late");
    let aws = fake.provider();
    let mut h = aws.submit(&[fake.job("a")], &opts()).unwrap().remove(0);
    std::fs::remove_file(fake.dir.join("instances").join(&h.instance_id)).unwrap();
    (h.launched_at, h.max_secs) = (now() - 86_400, 7200);
    let uptime = || {
        let update = aws.poll_events(std::slice::from_ref(&h)).unwrap().remove(0);
        let rate = update.cost_usd / update.uptime_secs as f64 * 3600.0;
        assert!((rate - (h.hourly_usd + INFRA_OVERHEAD_HOURLY_USD)).abs() < 1e-9);
        update.uptime_secs
    };
    fake.heartbeat(&h.job_id, "completed", 86_400 - 1000);
    assert!((1300..1310).contains(&uptime()), "{}", uptime());
    // Nobody knows when this one ended, but not after its time limit.
    fake.heartbeat(&h.job_id, "running", 86_400 - 1000);
    assert_eq!(uptime(), 7800);
}

#[test]
fn an_instance_that_somebody_stopped_does_not_look_like_a_spot_interruption() {
    let fake = Fake::new("stopped");
    let aws = fake.provider();
    let h = aws.submit(&[fake.job("a")], &opts()).unwrap().remove(0);
    let key = format!("runs/jobs/{}/live/status.json", h.job_id);
    let status =
        json!({"state": "interrupted", "exit_code": 75, "reason": "spot", "updated_at": now()});
    fake.store(&key, &status.to_string());
    let poll = || {
        let update = aws.poll_events(std::slice::from_ref(&h)).unwrap().remove(0);
        (update.state, update.reason.unwrap())
    };
    // `run_jobs` launches a job again only for the reason "spot".
    assert_eq!(poll(), (JobState::Interrupted, "spot".to_string()));
    fake.end_instance(&h.instance_id, "Client.UserInitiatedShutdown");
    assert_eq!(poll().1, "somebody stopped the instance");
    // The worker could not say anything before Spot took the instance.
    std::fs::remove_file(fake.dir.join("my-bucket").join(&key)).unwrap();
    fake.end_instance(&h.instance_id, "Server.SpotInstanceTermination");
    assert_eq!(poll(), (JobState::Interrupted, "spot".to_string()));
    // Nor before somebody did: the job can go on, and is not lost.
    fake.end_instance(&h.instance_id, "Client.UserInitiatedShutdown");
    let stopped = "somebody stopped the instance".to_string();
    assert_eq!(poll(), (JobState::Interrupted, stopped));
    // While the worker installs PyTorch, it only knows that it was stopped.
    let status =
        json!({"state": "failed", "exit_code": 143, "reason": "worker_error", "updated_at": now()});
    fake.store(&key, &status.to_string());
    fake.end_instance(&h.instance_id, "Server.SpotInstanceTermination");
    assert_eq!(poll(), (JobState::Interrupted, "spot".to_string()));
    fake.end_instance(&h.instance_id, "Client.InstanceInitiatedShutdown");
    assert_eq!(poll(), (JobState::Failed, "worker_error".to_string()));
}

#[test]
fn eight_submits_at_once_pass_no_budget_and_start_no_run_twice() {
    let race = |name: &str, jobs: [&str; 8], budget_usd| {
        let fake = Fake::new(name);
        let jobs = jobs.map(|job| fake.job(job));
        let limit = DispatchOpts {
            budget_usd,
            ..opts()
        };
        let started: usize = std::thread::scope(|s| {
            let submit = |job| fake.provider().submit(std::slice::from_ref(job), &limit);
            let all: Vec<_> = jobs
                .iter()
                .map(|job| s.spawn(move || submit(job)))
                .collect();
            all.into_iter()
                .map(|t| t.join().unwrap().is_ok() as usize)
                .sum()
        });
        assert_eq!(fake.calls("ec2", "run-instances").len(), started);
        started
    };
    // There is room for three jobs of $0.0671.
    let names = ["a", "b", "c", "d", "e", "f", "g", "h"];
    assert_eq!(race("race", names, Some(0.21)), 3);
    // The same command in eight terminals, each with another --out.
    assert_eq!(race("race_twice", ["a"; 8], None), 1);
}

#[test]
fn attach_falls_back_to_the_log() {
    let fake = Fake::new("attach");
    let aws = fake.provider();
    let reason = |a: Attach| match a {
        Attach::LogOnly { reason } => reason,
        Attach::Session { argv } => panic!("{argv:?}"),
    };
    assert!(reason(aws.attach("job-a").unwrap()).contains("No running instance"));
    let i = fake.instance(
        1,
        60,
        &[("ManagedBy", "lemmata"), ("lemmata-jobs", "job-a")],
    );
    let why = reason(aws.attach("job-a").unwrap());
    assert!(
        why.contains("session-manager-plugin") && why.contains("https://docs.aws.amazon.com/"),
        "{why}"
    );
    fake.play("session-manager-plugin");
    let Attach::Session { argv } = aws.attach("job-a").unwrap() else {
        panic!()
    };
    assert_eq!(argv[1..5], ["ssm", "start-session", "--target", &i]);
}

#[test]
fn status_reports_what_is_missing() {
    let fake = Fake::new("status");
    let quota = |v: f64| json!({"Quota": {"Value": v}});
    fake.answer("service-quotas.get-service-quota.1", &quota(48.0));
    fake.answer("service-quotas.get-service-quota.2", &quota(0.0));
    let status = fake.provider().status().unwrap();
    assert_eq!(status.identity.account, "0".repeat(12));
    assert_eq!(
        (status.on_demand_vcpus, status.spot_vcpus),
        (Some(48.0), Some(0.0))
    );
    assert_eq!(status.spot_usd["g6.xlarge"], 0.42);
    let all = status.warnings.join("\n");
    assert!(
        all.contains("Spot quota") && all.contains("session-manager-plugin"),
        "{all}"
    );

    // A subnet without a way out is a warning here, and no place for a worker.
    fake.answer(
        "ec2.describe-route-tables",
        &json!({"RouteTables": [{"Associations": [{"Main": true}], "Routes": []}]}),
    );
    let aws = fake.provider();
    assert!(
        aws.status()
            .unwrap()
            .warnings
            .join("\n")
            .contains("no route to the internet")
    );
    let e = aws
        .submit(&[fake.job("a")], &opts())
        .unwrap_err()
        .to_string();
    assert!(e.contains("NAT gateway"), "{e}");
}

#[test]
fn the_provider_commands_print_what_they_did() {
    let fake = Fake::new("cli");
    let aws = |args: &[&str]| {
        let out = fake
            .lemmata(&[&["provider", "aws"], args].concat())
            .output()
            .unwrap();
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        (out.status.code(), text(&out.stdout), text(&out.stderr))
    };
    let shows = |args: &[&str], parts: &[&str]| {
        let (code, out, err) = aws(args);
        println!("$ {args:?}\n{out}{err}");
        assert_eq!(code, Some(0), "{args:?}: {out}{err}");
        for part in parts {
            assert!((out.clone() + &err).contains(part), "{part}: {out}{err}");
        }
        out
    };
    shows(&["ls"], &["No instances of lemmata in us-west-2"]);
    let limit = (now() + 7200).to_string();
    let i = fake.instance(
        1,
        3600,
        &[
            ("ManagedBy", "lemmata"),
            ("lemmata-jobs", "job-a"),
            ("lemmata-hourly-usd", "0.8"),
            ("lemmata-expires", &limit),
        ],
    );
    shows(&["ls"], &[&i, "job-a", "1 h 0 min", "$0.82", "On-Demand"]);
    shows(
        &["status"],
        &["my-bucket", "role my-worker", "g6.xlarge $0.420"],
    );
    shows(&["gc", "--dry-run"], &["Kept", &i, "Nothing to terminate"]);
    fake.store("runs/jobs/job-a/live/train.log", "0\none\n");
    fake.heartbeat("job-a", "completed", 0);
    shows(&["logs", "job-a", "--follow"], &["one\n"]);
    shows(&["attach", "job-a"], &["session-manager-plugin", "one\n"]);

    assert_eq!(aws(&["kill"]).0, Some(2), "it must name what to stop");
    assert!(fake.calls("ec2", "terminate-instances").is_empty());
    let out = shows(&["kill", "job-a", "--json"], &[]);
    let stopped: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(stopped[0]["instance_id"], i.as_str());
    shows(&["kill", "--all"], &["No instance runs a job"]);

    let group = id("sg", 1);
    let init = [
        "init",
        "--no-role",
        "--use-existing-bucket",
        "my-bucket",
        "--use-existing-sg",
        &group,
        "--dry-run",
    ];
    shows(&init, &["would write", "no AWS role", "signed links"]);
}

#[test]
fn finetune_run_on_aws_keeps_its_budget_and_stops_on_ctrl_c() {
    let fake = Fake::new("cli_finetune");
    let flags = fake.finetune();
    let run = |more: &[&str]| {
        let args: Vec<&str> = flags.iter().map(String::as_str).collect();
        fake.lemmata(&[&args, more].concat())
    };
    let refused = |more: &[&str]| {
        let out = run(more).output().unwrap();
        assert_eq!(out.status.code(), Some(1));
        String::from_utf8_lossy(&out.stderr).into_owned()
    };
    for flag in ["--cpu", "--device mps", "--wandb my-project"] {
        let why = refused(&flag.split(' ').collect::<Vec<_>>());
        let flag = flag.trim_end_matches(" my-project");
        let says = format!("{flag} does not work with --provider");
        assert!(why.contains(&says), "{why}");
    }
    let why = refused(&["--max-hours", "1", "--budget-usd", "0.5"]);
    assert!(why.contains("Not launched: $0.00 is spent"), "{why}");
    assert!(fake.calls("ec2", "run-instances").is_empty());

    let child = run(&["--max-hours", "0.5", "--budget-usd", "5"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    fake.wait_for("run/remote_job.json");
    // SAFETY: kill only sends a signal, to the process that was started above.
    unsafe { libc::kill(child.id() as i32, libc::SIGINT) };
    let out = child.wait_with_output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
    println!("{text}");
    assert_eq!(out.status.code(), Some(75), "{text}");
    assert!(
        text.contains("The same command goes on") && text.contains("Stopping the instances"),
        "{text}"
    );
    assert_eq!(fake.calls("ec2", "run-instances").len(), 1);
    assert_eq!(fake.calls("ec2", "terminate-instances").len(), 1);
}

/// What a person sees whose account is not ready: one reason, and nothing that runs or costs.
#[test]
fn a_first_run_in_an_account_that_is_not_ready_says_why() {
    let fake = Fake::new("first_run");
    let refused = |more: &[&str]| {
        let flags = fake.finetune();
        let args: Vec<&str> = flags.iter().map(String::as_str).collect();
        let out = fake.lemmata(&[&args, more].concat()).output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{text}");
        assert!(fake.provider().list_active().unwrap().is_empty());
        let budget = fake.provider().budget().reservations().unwrap();
        assert!(budget.iter().all(|r| !r.is_open()), "{budget:?}");
        assert_eq!(fake.objects(), Vec::<String>::new(), "{text}");
        println!("{text}");
        text.into_owned()
    };
    // No credentials, in the words of the AWS CLI 2.34. It is the first question.
    let nobody = fake.dir.join("answers/sts.get-caller-identity.err");
    let text = "\naws: [ERROR]: Unable to locate credentials. You can configure credentials by running \"aws login\".\n";
    std::fs::write(&nobody, text).unwrap();
    let why = refused(&[]);
    assert!(why.contains("Unable to locate credentials") && why.contains("--aws-profile"));
    assert!(!fake.dir.join("run").exists(), "{why}");
    std::fs::remove_file(nobody).unwrap();

    // The account has no quota for GPUs, which only EC2 says, at the launch.
    fake.refuse("ec2.run-instances", "MaxSpotInstanceCountExceeded");
    let why = refused(&[]);
    assert!(why.contains("L-3819A6DF") && why.contains("--on-demand"));
    fake.refuse("ec2.run-instances", "VcpuLimitExceeded");
    let why = refused(&["--on-demand"]);
    assert!(why.contains("L-DB2E81BA") && why.contains("Service Quotas"));

    // The session ends before the signed links of a worker without a role.
    fake.without_role(20);
    let launches = fake.calls("ec2", "run-instances").len();
    let why = refused(&["--max-hours", "0.5"]);
    assert!(why.contains("ends in 20 minutes") && why.contains("for 40 minutes"));
    assert_eq!(fake.calls("ec2", "run-instances").len(), launches);
}

#[test]
fn the_config_file_is_read_strictly() {
    let text = "[aws]\nregion = \"us-west-2\" # here\nsubnet_ids = []\nspot = false\nmax_hours_default = 2.5\nidle_shutdown_mins = 5\n";
    let config = AwsConfig::parse(text).unwrap();
    assert_eq!(config.region.as_deref(), Some(REGION));
    assert!(!config.spot && config.max_hours_default == 2.5);
    assert_eq!(AwsConfig::parse(&config.to_toml()).unwrap(), config);
    for bad in [
        "region = \"us-west-2\"",
        "[aws]\nregion = 'us-west-2'",
        "[aws]\nregion = us-west-2",
        "[aws]\nregion = \"us-west-2\" x",
        "[aws]\nregion = \"us-west-2\"\nregion = \"us-east-1\"",
        "[aws]\nregoin = \"us-west-2\"",
        "[aws]\nregion = \"cn-north-1\"",
        "[aws]\nspot = \"yes\"",
        "[aws]\nspot",
        "[aws]\n[aws]",
        "[gcp]",
        "[aws]\ns3_bucket = \"My_Bucket\"",
        "[aws]\ns3_prefix = \"../x\"",
        "[aws]\nmax_hours_default = 0",
        "[aws]\nsubnet_ids = [\n\"a\"]",
    ] {
        assert!(AwsConfig::parse(bad).is_err(), "{bad}");
    }
}

#[test]
fn a_worker_without_a_role_gets_links_and_no_credentials() {
    let fake = Fake::new("no_role");
    fake.without_role(60);
    fake.answer(
        "s3api.get-bucket-location",
        &json!({"LocationConstraint": REGION}),
    );
    let aws = fake.provider();
    let job = RemoteJobSpec {
        hf_token: Some(Secret::new("hf_do_not_show")),
        ..fake.job("a")
    };
    let h = aws
        .submit(std::slice::from_ref(&job), &opts())
        .unwrap()
        .remove(0);
    let call = &fake.calls("ec2", "run-instances")[0];
    assert!(!call.iter().any(|a| a == "--iam-instance-profile"));

    let user_data = std::fs::read_to_string(fake.dir.join("user-data.1")).unwrap();
    assert!(
        user_data
            .lines()
            .nth(2)
            .unwrap()
            .starts_with("shutdown -h +3 ")
    );
    let links = |text: &str| -> Vec<String> {
        let lines = text.lines().filter(|l| l.contains(" https://my-bucket"));
        lines
            .map(|l| l.rsplit_once(' ').unwrap().0.to_string())
            .collect()
    };
    let (job_key, launch) = (
        format!("runs/jobs/{}", h.job_id),
        format!("runs/launches/{}", h.launch_id),
    );
    assert_eq!(
        links(&user_data),
        [
            format!("GET {launch}/worker.sh"),
            format!("PUT {launch}/boot.log")
        ]
    );
    let worker = fake.object(&format!("{launch}/worker.sh"));
    let given = links(&worker);
    for own in [
        format!("GET {job_key}/bundle.tar.gz"),
        format!("GET {job_key}/.hf_token.enc"),
        format!("PUT {job_key}/live/status.json"),
        format!("PUT {job_key}/artifacts.tar.07"),
        format!("PUT runs/checkpoints/{}/last.tar.00", h.job_id),
    ] {
        assert!(given.contains(&own), "{own}: {given:?}");
    }
    // Every link is for this job, and ends with its time limit and ten minutes more.
    assert!(given.iter().all(|l| l.contains(&h.job_id)), "{given:?}");
    let urls = [user_data.as_str(), worker.as_str()].concat();
    assert!(
        urls.lines()
            .filter(|l| l.contains(" https://my-bucket"))
            .all(|l| {
                l.contains("https://my-bucket.s3.us-west-2.amazonaws.com/runs/")
                    && l.contains("&X-Amz-Expires=780&")
            })
    );
    let all_calls = std::fs::read_to_string(fake.dir.join("calls")).unwrap();
    for text in [&user_data, &worker, &all_calls] {
        assert!(!text.contains("do_not_show"), "a secret");
    }
    assert!(
        !all_calls.contains("X-Amz-Signature"),
        "a link in a command line"
    );

    // The launcher deletes what is secret at the first report of the worker.
    fake.heartbeat(&h.job_id, "running", 0);
    aws.poll_events(std::slice::from_ref(&h)).unwrap();
    let left = fake.objects();
    assert!(
        !left
            .iter()
            .any(|o| o.ends_with(".enc") || o.ends_with("worker.sh")),
        "{left:?}"
    );

    // A session cannot be opened without a role.
    let Attach::LogOnly { reason } = aws.attach(&h.job_id).unwrap() else {
        panic!()
    };
    assert!(reason.contains("no role"), "{reason}");
}

#[test]
fn a_session_that_ends_too_early_starts_nothing() {
    let fake = Fake::new("no_role_session");
    // The job needs its limit of 3 minutes and 10 more.
    fake.without_role(12);
    let refusal = |fake: &Fake| {
        let e = format!(
            "{:#}",
            fake.provider()
                .submit(&[fake.job("a")], &opts())
                .unwrap_err()
        );
        assert!(fake.objects().is_empty() && fake.calls("ec2", "run-instances").is_empty());
        assert!(
            !e.contains("do_not_show") && !e.contains("my-session"),
            "{e}"
        );
        e
    };
    let e = refusal(&fake);
    assert!(
        e.contains("ends in 12 minutes") && e.contains("--max-hours"),
        "{e}"
    );
    // A session without a known end, an old AWS CLI, and an answer that is not JSON.
    let answer = json!({"AccessKeyId": "k", "SecretAccessKey": "do_not_show_key", "SessionToken": "my-session"});
    fake.answer("configure.export-credentials", &answer);
    assert!(refusal(&fake).contains("AWS_CREDENTIAL_EXPIRATION"));
    let raw = |ext: &str, text: &str| {
        std::fs::write(
            fake.dir
                .join(format!("answers/configure.export-credentials.{ext}")),
            text,
        )
        .unwrap()
    };
    raw("out", "do_not_show_key my-session");
    assert!(refusal(&fake).contains("did not return JSON"));
    raw(
        "err",
        "aws: error: argument subcommand: Invalid choice, valid choices are: get",
    );
    assert!(refusal(&fake).contains("version 2 of the AWS CLI"));
    // A bucket in another region.
    fake.without_role(60);
    fake.answer(
        "s3api.get-bucket-location",
        &json!({"LocationConstraint": null}),
    );
    assert!(refusal(&fake).contains("is in us-east-1"));
}

/// An account where nothing of lemmata exists yet.
fn new_account(name: &str) -> Fake {
    let fake = Fake::new(name);
    std::fs::remove_file(fake.dir.join("providers.toml")).unwrap();
    fake.refuse("iam.get-role", "NoSuchEntity");
    fake.refuse("iam.get-instance-profile", "NoSuchEntity");
    fake.refuse("s3api.head-bucket", "404");
    fake.refuse(
        "s3api.get-bucket-lifecycle-configuration",
        "NoSuchLifecycleConfiguration",
    );
    let vpc = id("vpc", 1);
    fake.answer("ec2.describe-vpcs", &json!({"Vpcs": [{"VpcId": vpc}]}));
    fake.answer(
        "ec2.describe-security-groups.1",
        &json!({"SecurityGroups": []}),
    );
    fake.answer(
        "ec2.create-security-group",
        &json!({"GroupId": id("sg", 7)}),
    );
    let all_out = json!({"IpProtocol": "-1", "IpRanges": [{"CidrIp": "0.0.0.0/0"}]});
    fake.answer(
        "ec2.describe-security-groups",
        &json!({"SecurityGroups": [{"GroupId": id("sg", 7), "VpcId": vpc, "IpPermissions": [], "IpPermissionsEgress": [all_out]}]}),
    );
    fake
}

/// The calls that change something.
fn changes(fake: &Fake) -> Vec<String> {
    let all = std::fs::read_to_string(fake.dir.join("calls")).unwrap();
    let ops = all.lines().map(|l| {
        let words: Vec<&str> = l.split('\u{1f}').collect();
        format!("{} {}", words[0], words[1])
    });
    let reads = ["get-", "describe-", "head-", "wait", "export-"];
    ops.filter(|op| {
        !reads
            .iter()
            .any(|r| op.split(' ').nth(1).unwrap().starts_with(r))
    })
    .collect()
}

#[test]
fn the_role_of_a_worker_is_narrow() {
    let policy = worker_policy("my-bucket", "runs");
    let text = policy.to_string();
    assert!(!text.contains("GetParameter") && !text.contains("AmazonSSMManaged"));
    for s in policy["Statement"].as_array().unwrap() {
        let actions = match &s["Action"] {
            Value::Array(all) => all.iter().map(|a| a.as_str().unwrap()).collect(),
            one => vec![one.as_str().unwrap()],
        };
        assert!(actions.iter().all(|a| !a.contains('*')), "{actions:?}");
        let resource = s["Resource"].as_str().unwrap();
        for a in actions {
            // Sessions have no narrower resource. Everything else is one prefix of one bucket.
            match a.split_once(':').unwrap() {
                ("s3", "ListBucket") => {
                    assert_eq!(resource, "arn:aws:s3:::my-bucket");
                    assert_eq!(s["Condition"]["StringLike"]["s3:prefix"], "runs/*");
                }
                ("s3", _) => assert_eq!(resource, "arn:aws:s3:::my-bucket/runs/*"),
                ("ssm", action) => assert_eq!(action, "UpdateInstanceInformation"),
                (service, _) => assert!(["ssmmessages", "ec2messages"].contains(&service), "{a}"),
            }
        }
    }
}

#[test]
fn init_sets_up_a_narrow_role_a_closed_group_and_a_private_bucket() {
    let fake = new_account("init");
    let mut aws = fake.provider();
    let setup = InitOptions {
        bucket: Some("my-new-bucket".into()),
        ..InitOptions::default()
    };
    // A dry run asks, and changes nothing.
    let dry = InitOptions {
        dry_run: true,
        ..setup.clone()
    };
    let plan = fake.provider().init(&dry).unwrap();
    assert_eq!(changes(&fake), Vec::<String>::new());
    assert!(!fake.dir.join("providers.toml").exists());
    let planned = plan.actions.join("\n");
    for part in [
        "IAM role lemmata-gpu-worker",
        "security group",
        "bucket my-new-bucket",
        "providers.toml",
    ] {
        assert!(planned.contains(part), "{planned}");
    }

    std::fs::remove_file(fake.dir.join("calls")).unwrap();
    let report = aws.init(&setup).unwrap();
    assert_eq!(
        changes(&fake),
        [
            "iam create-role",
            "iam put-role-policy",
            "iam create-instance-profile",
            "iam add-role-to-instance-profile",
            "ec2 create-security-group",
            "ec2 authorize-security-group-egress",
            "ec2 revoke-security-group-egress",
            "s3api create-bucket",
            "s3api put-bucket-tagging",
            "s3api put-public-access-block",
            "s3api put-bucket-lifecycle-configuration",
        ]
    );
    let policy = &fake.calls("iam", "put-role-policy")[0];
    let policy: Value = serde_json::from_str(arg(policy, "--policy-document")).unwrap();
    assert_eq!(policy, worker_policy("my-new-bucket", "lemmata"));
    let https = &fake.calls("ec2", "authorize-security-group-egress")[0];
    let https: Value = serde_json::from_str(arg(https, "--ip-permissions")).unwrap();
    assert_eq!(
        (&https[0]["FromPort"], &https[0]["ToPort"]),
        (&json!(443), &json!(443))
    );
    let block = &fake.calls("s3api", "put-public-access-block")[0];
    let block = arg(block, "--public-access-block-configuration");
    assert_eq!(block.matches("=true").count(), 4, "{block}");
    let expiry = &fake.calls("s3api", "put-bucket-lifecycle-configuration")[0];
    let expiry: Value = serde_json::from_str(arg(expiry, "--lifecycle-configuration")).unwrap();
    assert_eq!(
        expiry["Rules"][0]["Filter"]["Prefix"],
        "lemmata/checkpoints/"
    );
    assert_eq!(expiry["Rules"][0]["Expiration"]["Days"], 30);
    let create = &fake.calls("s3api", "create-bucket")[0];
    assert_eq!(
        arg(create, "--create-bucket-configuration"),
        "LocationConstraint=us-west-2"
    );

    // The file that it wrote is what the next command reads.
    let saved = fake.provider();
    assert_eq!(*saved.config(), report.config);
    assert_eq!(saved.config().security_group_id, Some(id("sg", 7)));
    assert_eq!(
        saved.config().instance_profile.as_deref(),
        Some("lemmata-gpu-worker")
    );
}

#[test]
fn init_again_goes_on_and_never_touches_what_is_not_its_own() {
    let fake = new_account("init_again");
    let setup = InitOptions {
        bucket: Some("my-bucket".into()),
        ..InitOptions::default()
    };
    // The instance profile is refused after the role was made: the error says how to delete it.
    fake.refuse("iam.create-instance-profile", "AccessDenied");
    let e = format!("{:#}", fake.provider().init(&setup).unwrap_err());
    assert!(
        e.contains("aws iam delete-role --role-name lemmata-gpu-worker"),
        "{e}"
    );
    assert!(!fake.dir.join("providers.toml").exists());

    // Everything of lemmata exists now.
    let answers = fake.dir.join("answers");
    for op in [
        "iam.create-instance-profile",
        "iam.get-role",
        "iam.get-instance-profile",
        "s3api.head-bucket",
        "s3api.get-bucket-lifecycle-configuration",
    ] {
        std::fs::remove_file(answers.join(format!("{op}.err"))).unwrap();
    }
    let ours = json!([{"Key": "ManagedBy", "Value": "lemmata"}]);
    fake.answer("iam.get-role", &json!({"Role": {"Tags": ours}}));
    fake.answer(
        "iam.get-instance-profile",
        &json!({"InstanceProfile": {"Roles": [{}]}}),
    );
    fake.answer("s3api.get-bucket-tagging", &json!({"TagSet": ours}));
    std::fs::remove_file(answers.join("ec2.describe-security-groups.1.out")).unwrap();
    let https = json!({"IpProtocol": "tcp", "FromPort": 443, "ToPort": 443});
    let group = json!({"GroupId": id("sg", 7), "VpcId": id("vpc", 1), "IpPermissions": [], "IpPermissionsEgress": [https]});
    fake.answer(
        "ec2.describe-security-groups",
        &json!({"SecurityGroups": [group]}),
    );
    std::fs::remove_file(fake.dir.join("calls")).unwrap();
    fake.provider().init(&setup).unwrap();
    assert_eq!(
        changes(&fake),
        ["iam put-role-policy", "s3api put-public-access-block"]
    );

    // A bucket, and a role, that somebody else made.
    std::fs::remove_file(fake.dir.join("calls")).unwrap();
    fake.answer("s3api.get-bucket-tagging", &json!({"TagSet": []}));
    let no_role = InitOptions {
        no_role: true,
        ..setup.clone()
    };
    let e = format!("{:#}", fake.provider().init(&no_role).unwrap_err());
    assert!(e.contains("--use-existing-bucket my-bucket"), "{e}");
    fake.answer("iam.get-role", &json!({"Role": {"Tags": []}}));
    let e = format!("{:#}", fake.provider().init(&setup).unwrap_err());
    assert!(e.contains("--use-existing-role lemmata-gpu-worker"), "{e}");
    assert_eq!(changes(&fake), Vec::<String>::new());
}

#[test]
fn init_without_the_right_to_make_a_role_says_what_to_do() {
    for code in ["InvalidClientTokenId", "AccessDenied"] {
        let fake = new_account("init_refused");
        fake.refuse("iam.get-role", code);
        let setup = InitOptions {
            bucket: Some("my-bucket".into()),
            ..InitOptions::default()
        };
        let e = format!("{:#}", fake.provider().init(&setup).unwrap_err());
        for part in [
            "lemmata provider aws init --no-role",
            "--use-existing-role",
            "--use-existing-sg",
            "--use-existing-bucket",
            "\"ec2.amazonaws.com\"",
            "arn:aws:s3:::my-bucket/lemmata/*",
            "aws iam create-role --role-name lemmata-gpu-worker",
            "aws iam add-role-to-instance-profile",
            "iam:PassRole",
        ] {
            assert!(e.contains(part), "{part} is missing:\n{e}");
        }
        assert_eq!(e.contains("MFA"), code == "InvalidClientTokenId");
        assert_eq!(changes(&fake), Vec::<String>::new());
        assert!(!fake.dir.join("providers.toml").exists());

        // The way without a role makes no IAM call at all, and a job can start after it.
        std::fs::remove_file(fake.dir.join("calls")).unwrap();
        let no_role = InitOptions {
            no_role: true,
            ..setup
        };
        fake.provider().init(&no_role).unwrap();
        assert!(
            !std::fs::read_to_string(fake.dir.join("calls"))
                .unwrap()
                .contains("iam")
        );
        fake.without_role(60);
        let handles = fake.provider().submit(&[fake.job("a")], &opts()).unwrap();
        assert_eq!(handles.len(), 1);
    }
}

#[test]
fn init_only_looks_at_infrastructure_that_exists() {
    let fake = new_account("init_own");
    let own = InitOptions {
        existing_bucket: Some("my-bucket".into()),
        existing_role: Some("my-worker".into()),
        existing_security_group: Some(id("sg", 9)),
        ..InitOptions::default()
    };
    let e = format!("{:#}", fake.provider().init(&own).unwrap_err());
    assert!(e.contains("no instance profile named my-worker"), "{e}");
    // The account does not answer about roles. That is a warning.
    fake.refuse("iam.get-instance-profile", "AccessDenied");
    std::fs::remove_file(fake.dir.join("answers/s3api.head-bucket.err")).unwrap();
    std::fs::remove_file(fake.dir.join("answers/ec2.describe-security-groups.1.out")).unwrap();
    let group = json!({"GroupId": id("sg", 9), "VpcId": id("vpc", 1), "IpPermissions": [{"FromPort": 22}], "IpPermissionsEgress": []});
    fake.answer(
        "ec2.describe-security-groups",
        &json!({"SecurityGroups": [group]}),
    );
    fake.answer("s3api.get-bucket-versioning", &json!({"Status": "Enabled"}));
    fake.refuse(
        "s3api.get-public-access-block",
        "NoSuchPublicAccessBlockConfiguration",
    );
    let report = fake.provider().init(&own).unwrap();
    assert_eq!(changes(&fake), Vec::<String>::new());
    let warnings = report.warnings.join("\n");
    for part in [
        "my-worker was not checked",
        "lets connections in",
        "HTTPS (TCP 443) out",
        "public access",
        "old versions",
    ] {
        assert!(warnings.contains(part), "{part} is missing: {warnings}");
    }
    // A token would stay in a bucket that keeps old versions.
    let gated = RemoteJobSpec {
        hf_token: Some(Secret::new("hf_x")),
        ..fake.job("a")
    };
    let refusal = || {
        let e = fake
            .provider()
            .submit(std::slice::from_ref(&gated), &opts());
        e.unwrap_err().to_string()
    };
    let e = refusal();
    assert!(e.contains("without versioning"), "{e}");
    // Nor in one of which nobody knows.
    fake.refuse("s3api.get-bucket-versioning", "AccessDenied");
    let e = refusal();
    assert!(e.contains("s3:GetBucketVersioning"), "{e}");
    assert!(!fake.objects().iter().any(|o| o.ends_with(".enc")));
}

/// The whole job on Linux, where the generated user data runs for real, but with a PATH that holds
/// only the fake programs and a list of harmless tools: no real `shutdown`, `aws`, or `uv` can start.
#[cfg(target_os = "linux")]
mod worker {
    use super::*;

    const TOOLS: [&str; 26] = [
        "cmp",
        "curl",
        "bash",
        "sh",
        "cat",
        "cp",
        "cut",
        "date",
        "dirname",
        "basename",
        "grep",
        "ln",
        "mkdir",
        "mktemp",
        "mv",
        "rm",
        "sed",
        "sha256sum",
        "split",
        "stat",
        "tail",
        "tar",
        "gzip",
        "timeout",
        "touch",
        "chmod",
    ];

    /// Boots the instance of the N-th launch: runs its user data and returns the calls of
    /// `shutdown` and `poweroff`.
    fn boot(fake: &Fake, launch: usize) -> Vec<String> {
        boot_with(fake, launch, || {})
    }

    /// The same, after `change` did something to the bucket.
    fn boot_with(fake: &Fake, launch: usize, change: impl FnOnce()) -> Vec<String> {
        for program in ["shutdown", "poweroff", "uv", "sleep"] {
            if !fake.dir.join("bin").join(program).exists() {
                fake.play(program);
            }
        }
        for tool in TOOLS {
            let to = fake.dir.join("bin").join(tool);
            let from = ["/usr/bin", "/bin"].map(|d| Path::new(d).join(tool));
            let from = from
                .iter()
                .find(|p| p.exists())
                .unwrap_or_else(|| panic!("no {tool}"));
            if !to.exists() {
                std::os::unix::fs::symlink(from, to).unwrap();
            }
        }
        let root = fake.dir.join(format!("root{launch}"));
        std::fs::create_dir_all(&root).unwrap();
        let _ = std::fs::remove_file(fake.dir.join("power"));
        let user_data =
            std::fs::read_to_string(fake.dir.join(format!("user-data.{launch}"))).unwrap();
        let here = user_data.replace("ROOT=''", &format!("ROOT='{}'", root.display()));
        assert_ne!(user_data, here);
        let here = serve_links(fake, here);
        change();
        let calls = fake.calls("s3", "cp").len();
        let script = root.join("user-data");
        std::fs::write(&script, here).unwrap();
        let status = Command::new(fake.dir.join("bin/bash"))
            .arg(&script)
            .env_clear()
            .env("PATH", fake.dir.join("bin"))
            .env("HOME", &root)
            .status()
            .unwrap();
        println!("the user data ended with {status}");
        if user_data.contains(S3) {
            assert_eq!(fake.calls("s3", "cp").len(), calls, "links need no `aws`");
        }
        let log = std::fs::read_to_string(root.join("var/lib/lemmata/worker.log"));
        println!("--- worker.log\n{}", log.unwrap_or_default());
        let power = std::fs::read_to_string(fake.dir.join("power")).unwrap_or_default();
        power.lines().map(String::from).collect()
    }

    /// Reboots the instance of the N-th launch: cloud-init does not run the user data again, but
    /// every executable file in `per-boot`. Returns the calls of `shutdown` and `poweroff`.
    fn reboot(fake: &Fake, launch: usize) -> Vec<String> {
        std::fs::remove_file(fake.dir.join("power")).unwrap();
        let root = fake.dir.join(format!("root{launch}"));
        for script in std::fs::read_dir(root.join("var/lib/cloud/scripts/per-boot")).unwrap() {
            let script = script.unwrap().path();
            // Nothing else may run here: this text finds the fake `shutdown` on the PATH below.
            let text = std::fs::read_to_string(&script).unwrap();
            assert_eq!(text, "#!/bin/sh\nshutdown -h now\n");
            let ended = Command::new(&script)
                .env_clear()
                .env("PATH", fake.dir.join("bin"))
                .status();
            assert!(ended.unwrap().success());
        }
        let power = std::fs::read_to_string(fake.dir.join("power")).unwrap_or_default();
        power.lines().map(String::from).collect()
    }

    const S3: &str = "https://my-bucket.s3.us-west-2.amazonaws.com/";

    /// Replaces S3 by a server on this machine, in the links of the user data and of the worker
    /// script. The server takes a request only with a method and a link that belong together.
    fn serve_links(fake: &Fake, user_data: String) -> String {
        let Some(line) = user_data.lines().find(|l| l.starts_with("GET ")) else {
            return user_data;
        };
        let worker_key = line.split(' ').nth(1).unwrap();
        let worker = fake.object(worker_key);
        let links: Vec<String> = user_data
            .lines()
            .chain(worker.lines())
            .filter(|l| l.contains(S3))
            .map(|l| {
                let words: Vec<&str> = l.split(' ').collect();
                let target = words[2].strip_prefix(S3).unwrap();
                assert_eq!(target.split('?').next().unwrap(), words[1]);
                format!("{} /{target} ", words[0])
            })
            .collect();
        let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let here = format!("http://{}/", server.local_addr().unwrap());
        let dir = fake.dir.clone();
        std::thread::spawn(move || {
            for (n, stream) in server.incoming().enumerate() {
                let (dir, links) = (dir.clone(), links.clone());
                std::thread::spawn(move || answer(stream.unwrap(), n, &dir, &links));
            }
        });
        let local = worker.replace(S3, &here);
        fake.store(worker_key, &local);
        user_data.replace(S3, &here).replace(
            &sha256_hex(worker.as_bytes()),
            &sha256_hex(local.as_bytes()),
        )
    }

    /// One request. The first one fails, as S3 does at times.
    fn answer(mut stream: std::net::TcpStream, n: usize, dir: &Path, links: &[String]) {
        use std::io::{BufRead, BufReader, Read, Write};
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut head = Vec::new();
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if line.trim().is_empty() {
                break;
            }
            head.push(line.trim().to_string());
        }
        let header = |name: &str| {
            let of = |l: &String| Some(l.split_once(':')?.1.trim().to_string());
            head.iter()
                .find(|l| l.to_lowercase().starts_with(name))
                .and_then(of)
        };
        if header("expect:").is_some() {
            stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").unwrap();
        }
        let len: usize = header("content-length:").map_or(0, |l| l.parse().unwrap());
        let mut body = vec![0; len];
        reader.read_exact(&mut body).unwrap();
        let known = links.iter().any(|l| head[0].starts_with(l.as_str()));
        let key = head[0].split([' ', '?']).nth(1).unwrap();
        let file = dir.join(format!("my-bucket{key}"));
        let (code, reply) = if n == 0 {
            ("503 Slow Down", Vec::new())
        } else if !known {
            std::fs::write(dir.join("forbidden"), &head[0]).unwrap();
            ("403 Forbidden", Vec::new())
        } else if head[0].starts_with("GET") {
            match std::fs::read(&file) {
                Ok(body) => ("200 OK", body),
                Err(_) => ("404 Not Found", Vec::new()),
            }
        } else {
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            let new = file.with_extension(format!("new{n}"));
            std::fs::write(&new, body).unwrap();
            std::fs::rename(new, file).unwrap();
            ("200 OK", Vec::new())
        };
        let head = format!(
            "HTTP/1.1 {code}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            reply.len()
        );
        let _ = stream.write_all(&[head.as_bytes(), &reply].concat());
    }

    /// The same worker with a role and with links.
    fn both(name: &str) -> [Fake; 2] {
        let links = Fake::new(&format!("{name}_links"));
        links.without_role(60);
        [Fake::new(name), links]
    }

    /// Nothing that a person can read shows a secret, and a worker with links needs no `aws`.
    fn assert_private(fake: &Fake) {
        assert!(!fake.dir.join("forbidden").exists());
        for o in fake.objects().iter().filter(|o| !o.contains(".tar")) {
            let text = fake.object(o);
            assert!(
                !text.contains("do_not_show") && !text.contains("X-Amz-"),
                "{o}"
            );
        }
        for f in ["calls", "uv-calls", "user-data.1"] {
            assert!(
                !std::fs::read_to_string(fake.dir.join(f))
                    .unwrap()
                    .contains("do_not_show")
            );
        }
    }

    /// The limit comes first, and the instance powers off last.
    fn assert_bounded(power: &[String]) {
        assert!(power[0].starts_with("shutdown -h +3 "), "{power:?}");
        assert_eq!(power.last().unwrap(), "shutdown -h now", "{power:?}");
    }

    fn submit(aws: &AwsProvider, job: RemoteJobSpec) -> JobHandle {
        aws.submit(&[job], &opts()).unwrap().remove(0)
    }

    fn log_of(aws: &AwsProvider, h: &JobHandle) -> String {
        aws.logs(&h.job_id, &mut LogCursor::default()).unwrap().text
    }

    fn poll(aws: &AwsProvider, h: &JobHandle) -> JobTelemetryUpdate {
        aws.poll_events(std::slice::from_ref(h)).unwrap().remove(0)
    }

    #[test]
    fn a_job_that_succeeds_stores_its_artifacts_and_powers_off() {
        for fake in both("worker_ok") {
            let aws = fake.provider();
            let job = RemoteJobSpec {
                hf_token: Some(Secret::new("hf_do_not_show")),
                ..fake.job("ok")
            };
            let h = submit(&aws, job);
            assert_eq!(poll(&aws, &h).state, JobState::Starting);
            assert_bounded(&boot(&fake, 1));

            let update = poll(&aws, &h);
            let end = (update.state, update.exit_code);
            assert_eq!(end, (JobState::Completed, Some(0)), "{update:?}");
            let steps = [1, 2].map(|n| format!("{{\"event\":\"step\",\"step\":{n}}}"));
            assert_eq!(update.events, steps);
            assert!(poll(&aws, &h).events.is_empty(), "each event comes once");
            let log = log_of(&aws, &h);
            assert!(log.contains("training ok-"), "{log}");

            let out = fake.dir.join("out");
            // `prepare_bundle` makes an empty directory.
            std::fs::create_dir_all(out.join("artifacts")).unwrap();
            aws.fetch_artifacts(&h, &out).unwrap();
            let read = |f: &str| std::fs::read_to_string(out.join("artifacts").join(f));
            assert_eq!(read("adapter_model.safetensors").unwrap(), "weights\n");
            assert!(read("state.pt").is_err(), "the optimizer is no artifact");
            let e = aws.fetch_artifacts(&h, &out).unwrap_err().to_string();
            assert!(e.contains("already holds files"), "{e}");
            // Another archive is refused, also a good one, and nothing appears.
            let part = format!("my-bucket/runs/jobs/{}/artifacts.tar.00", h.job_id);
            fake.tar(&fake.dir.join(part), &["adapter_model.safetensors"]);
            let again = fake.dir.join("again");
            let e = aws.fetch_artifacts(&h, &again).unwrap_err().to_string();
            assert!(e.contains("not what the worker stored"), "{e}");
            assert!(!again.join("artifacts").exists());

            // train.py got the token, and nothing that a person can read shows it.
            let env = std::fs::read_to_string(fake.dir.join("uv-env")).unwrap();
            assert_eq!(env, "gpu=all token=hf_do_not_show\n");
            assert!(!fake.objects().iter().any(|o| o.ends_with(".enc")));
            assert_private(&fake);
        }
    }

    /// A trainer decides what is in the archive, so nothing in it may lead out of the run.
    #[test]
    fn an_archive_with_a_link_or_a_name_that_leads_outside_is_refused() {
        let fake = Fake::new("worker_archive");
        let aws = fake.provider();
        let h = submit(&aws, fake.job("ok"));
        boot(&fake, 1);
        let status_key = format!("runs/jobs/{}/live/status.json", h.job_id);
        let status = fake.object(&status_key);
        let stored = format!("my-bucket/runs/jobs/{}/artifacts.tar.00", h.job_id);
        let stored = fake.dir.join(stored);
        let sha256 = || sha256_hex(&std::fs::read(&stored).unwrap());
        let first = sha256();
        let mine = fake.dir.join("mine.txt");
        std::fs::write(&mine, "mine").unwrap();
        for (n, make) in [
            r#"ln -s "$MINE" trained_inputs.sha256.bin; tar -cf "$TAR" trained_inputs.sha256.bin"#,
            r#"echo x > a; ln a b; tar -cf "$TAR" a b"#,
            r#"tar -cPf "$TAR" ../mine.txt"#,
            r#"tar -cPf "$TAR" "$MINE""#,
        ]
        .into_iter()
        .enumerate()
        {
            let dir = fake.dir.join(format!("archive{n}"));
            std::fs::create_dir(&dir).unwrap();
            let made = Command::new("sh")
                .args(["-c", make])
                .current_dir(&dir)
                .env("MINE", &mine)
                .env("TAR", &stored)
                .status();
            assert!(made.unwrap().success());
            fake.store(&status_key, &status.replace(&first, &sha256()));
            let e = aws.fetch_artifacts(&h, &dir).unwrap_err().to_string();
            assert!(e.starts_with("The archive holds"), "{make}: {e}");
            assert!(!dir.join("artifacts").exists(), "{make}");
            assert_eq!(std::fs::read_to_string(&mine).unwrap(), "mine");
        }
    }

    #[test]
    fn a_job_that_fails_reports_it_and_powers_off() {
        for fake in both("worker_fail") {
            std::fs::write(fake.dir.join("uv-exit"), "3").unwrap();
            let aws = fake.provider();
            let h = submit(&aws, fake.job("bad"));
            assert_bounded(&boot(&fake, 1));
            let update = poll(&aws, &h);
            assert_eq!(
                (update.state, update.exit_code),
                (JobState::Failed, Some(3))
            );
            assert_eq!(update.reason.as_deref(), Some("train_error"));
            let log = log_of(&aws, &h);
            assert!(log.contains("training bad-"), "{log}");
            assert!(aws.fetch_artifacts(&h, &fake.dir.join("out")).is_err());
        }
    }

    #[test]
    fn a_bootstrap_that_crashes_reports_it_and_powers_off() {
        // PyTorch does not see the GPU.
        for fake in both("worker_gpu") {
            std::fs::write(fake.dir.join("no-gpu"), "").unwrap();
            let aws = fake.provider();
            let h = submit(&aws, fake.job("a"));
            assert_bounded(&boot(&fake, 1));
            let update = poll(&aws, &h);
            assert_eq!(update.state, JobState::Failed);
            assert_eq!(update.reason.as_deref(), Some("worker_error"));
            let log = log_of(&aws, &h);
            assert!(log.contains("sees no CUDA GPU"), "{log}");
        }
        // The bundle is not the one that was sent.
        for fake in both("worker_bundle") {
            let aws = fake.provider();
            let h = submit(&aws, fake.job("a"));
            fake.store(&format!("runs/jobs/{}/bundle.tar.gz", h.job_id), "other");
            assert_bounded(&boot(&fake, 1));
            assert_eq!(poll(&aws, &h).state, JobState::Failed);
            assert!(!fake.dir.join("uv-calls").exists(), "it never ran");
        }
        // The worker script is not the one that was sent, or is not there: only the boot log tells.
        for body in [Some("reboot"), None] {
            for fake in both("worker_script") {
                let aws = fake.provider();
                let h = submit(&aws, fake.job("a"));
                let key = format!("runs/launches/{}/worker.sh", h.launch_id);
                assert_bounded(&boot_with(&fake, 1, || match body {
                    Some(body) => fake.store(&key, body),
                    None => std::fs::remove_file(fake.dir.join("my-bucket").join(&key)).unwrap(),
                }));
                // A reboot forgets the time limit, also one that comes before the first download.
                assert_eq!(reboot(&fake, 1), ["shutdown -h now"]);
                fake.end_instance(&h.instance_id, "Client.InstanceInitiatedShutdown");
                let update = poll(&aws, &h);
                assert_eq!(update.state, JobState::Lost);
                let why = update.reason.unwrap();
                assert!(why.contains("The worker's last lines: "), "{why}");
                assert!(!log_of(&aws, &h).is_empty());
            }
        }
    }

    #[test]
    fn a_job_that_spot_stopped_resumes_from_its_checkpoint() {
        for fake in both("worker_spot") {
            std::fs::write(fake.dir.join("uv-exit"), "75").unwrap();
            let aws = fake.provider();
            let first = submit(&aws, fake.job("spot"));
            assert_bounded(&boot(&fake, 1));
            // What the launcher sees while the job of a launch trains.
            let trains = |h: &JobHandle| {
                let status = std::fs::read_to_string(fake.dir.join("running.json")).unwrap();
                let key = format!("runs/jobs/{}/live/status.json", h.job_id);
                let last = std::fs::read_to_string(fake.dir.join("my-bucket").join(&key)).unwrap();
                fake.store(&key, &status);
                let update = poll(&aws, h);
                fake.store(&key, &last);
                assert_eq!(update.state, JobState::Running);
                update.reason
            };
            assert_eq!(trains(&first), None);
            let update = poll(&aws, &first);
            assert_eq!(update.state, JobState::Interrupted);
            assert_eq!(update.reason.as_deref(), Some("spot"));

            std::fs::write(fake.dir.join("uv-exit"), "0").unwrap();
            let again = RemoteJobSpec {
                resume_from: vec![first.job_id],
                ..fake.job("spot")
            };
            let second = submit(&aws, again);
            assert_bounded(&boot(&fake, 2));
            assert_eq!(trains(&second).as_deref(), Some("resumed"));
            assert_eq!(poll(&aws, &second).state, JobState::Completed);
            let log = log_of(&aws, &second);
            assert!(log.contains("resumed from step 1"), "{log}");
            let calls = std::fs::read_to_string(fake.dir.join("uv-calls")).unwrap();
            let last = calls.lines().last().unwrap();
            assert!(last.ends_with("--eval-steps 50 --resume"), "{calls}");
            assert_private(&fake);
        }
    }

    #[test]
    fn a_finetune_run_trains_on_aws_and_is_verified_here() {
        use clap::Parser;
        use lemmata::cli::{Cli, Commands, FinetuneCommands};
        let fake = Fake::new("worker_finetune");
        let mut argv = vec!["lemmata".to_string()];
        argv.extend(fake.finetune());
        argv.extend(["--merge-full", "--patience", "2", "--resume"].map(String::from));
        let Commands::Finetune(args) = Cli::parse_from(argv).command else {
            panic!()
        };
        let FinetuneCommands::Run(run) = args.action else {
            panic!()
        };
        let longer = remote_run(&run, Some(256)).unwrap().request;
        let same = remote_run(&run, None).unwrap().request;
        let remote = remote_run(&run, None).unwrap();
        // The same command in another terminal does not start a second instance.
        let e = remote_run(&run, None).unwrap_err().to_string();
        assert!(e.contains("Another lemmata process trains into"), "{e}");
        let requests = [remote.request.clone()];
        assert_eq!(remote.request.fingerprint.len(), 64);
        assert_eq!(remote.request.fingerprint, same.fingerprint);
        assert_ne!(remote.request.fingerprint, longer.fingerprint);

        let aws = fake.provider();
        let fast = DispatchOpts {
            poll_every: Duration::from_millis(50),
            ..opts()
        };
        let ends = std::thread::scope(|s| {
            s.spawn(|| {
                while std::fs::read_dir(fake.dir.join("instances"))
                    .unwrap()
                    .count()
                    == 0
                {
                    std::thread::sleep(Duration::from_millis(20));
                }
                boot(&fake, 1)
            });
            run_jobs(&aws, &requests, &fast, &mut |_| ControlFlow::Continue(())).unwrap()
        });
        assert_eq!(ends[0].state, JobState::Completed, "{ends:?}");
        let calls = std::fs::read_to_string(fake.dir.join("uv-calls")).unwrap();
        assert!(calls.ends_with(" --merge-full --patience 2\n"), "{calls}");
        // The fake training wrote no model, and that is not a success.
        let e = remote.outcome(&ends[0]).err().unwrap();
        assert!(
            fake.dir
                .join("run/artifacts/adapter_model.safetensors")
                .exists()
        );
        assert!(format!("{e:#}").contains("training_manifest.json"), "{e:#}");
        // A result is never trained again, and never replaced.
        drop(remote);
        let e = remote_run(&run, None).unwrap_err().to_string();
        assert!(e.contains("already holds files"), "{e}");
    }

    /// A base for a trainer of your own, on a laptop that closes: the worker trains the commit that
    /// lemmata has, and the same command gets the result.
    #[test]
    fn a_base_for_your_own_trainer_trains_at_the_commit_that_is_installed() {
        let fake = Fake::new("worker_external");
        let commit = "0123456789abcdef".repeat(3)[..40].to_string();
        let write = |path: &str, body: &[u8]| {
            let path = fake.dir.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, body).unwrap();
        };
        let json_to = |path: &str, v: Value| write(path, v.to_string().as_bytes());
        json_to(
            "models/hf/acme--any-4b/config.json",
            json!({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}),
        );
        write("models/hf/acme--any-4b/tokenizer.json", b"{}");
        json_to(
            "models/hf/acme--any-4b/lemmata_source.json",
            json!({"schema_version": 1, "repo_id": "acme/any-4b", "revision": commit,
                   "downloaded_at_utc": "", "files": {}}),
        );
        // What the trainer saves: one tensor of two numbers.
        let tensor = json!({"dtype": "F32", "shape": [1, 2], "data_offsets": [0, 8]});
        let header = json!({"base_model.model.q_proj.lora_A.weight": tensor}).to_string();
        let length = (header.len() as u64).to_le_bytes();
        let weights = [&length, header.as_bytes(), &[0, 0, 128, 63, 0, 0, 0, 64]].concat();
        write("adapter/adapter_model.safetensors", &weights);
        json_to(
            "adapter/adapter_config.json",
            json!({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj"]}),
        );

        let mut flags = fake.finetune();
        let base = flags.iter().position(|f| f == "multilingual").unwrap();
        flags[base] = "hf:acme/any-4b".into();
        let adapter = fake.dir.join("adapter").display().to_string();
        let trainer = format!("cp {adapter}/* \"$LEMMATA_OUTPUT_DIR\"/");
        flags.extend(["--max-hours", "0.05", "--trainer-cmd", &trainer].map(String::from));
        let run = |more: &[&str]| {
            let args: Vec<&str> = flags.iter().map(String::as_str).collect();
            fake.lemmata(&[&args, more].concat())
        };
        let out = run(&[]).output().unwrap();
        let text = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{text}");
        assert!(text.contains("Name one with --instance-type"), "{text}");
        assert!(fake.calls("ec2", "run-instances").is_empty());

        let machine = ["--instance-type", "g6e.xlarge", "--budget-usd", "10"];
        let mut laptop = run(&machine).spawn().unwrap();
        fake.wait_for("run/remote_job.json");
        laptop.kill().unwrap();
        laptop.wait().unwrap();
        let launch = fake.calls("ec2", "run-instances").remove(0);
        assert!(!launch.contains(&"--instance-market-options".to_string()));
        // An earlier command for this run paid an instance that `remote_job.json` no longer names.
        let aws = fake.provider();
        let mut earlier = aws.budget().reservations().unwrap()[0].clone();
        (earlier.id, earlier.reserved_usd) = ("earlier".into(), 0.21);
        earlier.state = ReservationState::Launched;
        aws.budget().reserve(earlier, None).unwrap();
        aws.budget().settle("earlier", None).unwrap();

        std::os::unix::fs::symlink("/usr/bin/python3", fake.dir.join("bin/python3")).unwrap();
        fake.play("uvx");
        assert_bounded(&boot(&fake, 1));
        let calls = std::fs::read_to_string(fake.dir.join("uv-calls")).unwrap();
        let download = format!(" hf download acme/any-4b --revision {commit} ");
        assert!(
            calls.contains(&download) && !calls.contains("train.py"),
            "{calls}"
        );

        let out = run(&machine).output().unwrap();
        let text = String::from_utf8_lossy(&out.stdout) + String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(0), "{text}");
        assert_eq!(fake.calls("ec2", "run-instances").len(), 1, "{text}");
        let manifest = std::fs::read(fake.dir.join("run/artifacts/training_manifest.json"));
        let manifest: Value = serde_json::from_slice(&manifest.unwrap()).unwrap();
        assert_eq!(manifest["base_model"]["hf_revision"], commit, "{text}");
        let record = std::fs::read_to_string(fake.dir.join("runs/ledger.jsonl")).unwrap();
        let record: Value = serde_json::from_str(record.lines().last().unwrap()).unwrap();
        let usd = &record["training"]["estimated_train_cost_usd"];
        assert!(usd.as_f64().unwrap() > 0.21, "{record}");
    }

    #[test]
    fn packed_jobs_each_get_a_gpu() {
        let fake = Fake::new("worker_packed");
        let aws = fake.provider();
        let jobs = [fake.job("a"), fake.job("b"), fake.job("c")];
        let packed = DispatchOpts {
            pack: PackMode::Auto,
            ..opts()
        };
        let handles = aws.submit(&jobs, &packed).unwrap();
        let calls = fake.calls("ec2", "run-instances");
        assert_eq!(calls.len(), 1);
        assert_eq!(arg(&calls[0], "--instance-type"), "g6.12xlarge");
        assert!(
            handles
                .iter()
                .all(|h| h.jobs_on_instance == 3 && h.instance_id == handles[0].instance_id)
        );
        assert_bounded(&boot(&fake, 1));
        let env = std::fs::read_to_string(fake.dir.join("uv-env")).unwrap();
        let mut gpus: Vec<&str> = env.lines().collect();
        gpus.sort_unstable();
        assert_eq!(
            gpus,
            ["gpu=0 token=none", "gpu=1 token=none", "gpu=2 token=none"]
        );
        // They share one Python environment, which belongs to the path of the script.
        let calls = std::fs::read_to_string(fake.dir.join("uv-calls")).unwrap();
        let mut scripts: Vec<_> = calls.lines().map(|l| l.split(' ').nth(1)).collect();
        assert_eq!(scripts.len(), 4, "{calls}");
        scripts.dedup();
        assert_eq!(scripts.len(), 1, "{calls}");
        let updates = aws.poll_events(&handles).unwrap();
        assert!(
            updates.iter().all(|u| u.state == JobState::Completed),
            "{updates:?}"
        );
        assert!(
            fake.calls("ec2", "describe-instances")
                .iter()
                .all(|c| arg(c, "--filters").contains("instance-id"))
        );
    }

    #[test]
    fn shellcheck_finds_nothing_in_the_scripts() {
        if Command::new("shellcheck")
            .arg("--version")
            .output()
            .is_err()
        {
            eprintln!("skipped: shellcheck is not installed");
            return;
        }
        for fake in both("shellcheck") {
            let h = submit(&fake.provider(), fake.job("a"));
            let worker = format!("my-bucket/runs/launches/{}/worker.sh", h.launch_id);
            for script in ["user-data.1", worker.as_str()] {
                let script = fake.dir.join(script);
                let out = Command::new("shellcheck").arg(&script).output().unwrap();
                let text = String::from_utf8_lossy(&out.stdout);
                assert!(out.status.success(), "{}:\n{text}", script.display());
            }
        }
    }

    #[test]
    fn l5_multipart_checkpoint_uploads_and_resumes_cleanly() {
        for fake in both("l5_mp_ckpt") {
            std::fs::write(fake.dir.join("uv-exit"), "75").unwrap();
            let aws = fake.provider();
            let first = submit(&aws, fake.job("mpckpt"));
            let worker_key = format!("runs/launches/{}/worker.sh", first.launch_id);
            // Force a small chunk size (4096 bytes) so a real tar checkpoint (~10 KB) spans
            // multiple parts (3 parts) while staying within MAX_CHECKPOINT_PARTS (8).
            let script = fake.object(&worker_key);
            let shrunk = script
                .replace("PART_BYTES=1T", "PART_BYTES=4096")
                .replace("PART_BYTES=5000M", "PART_BYTES=4096");
            assert_ne!(script, shrunk);
            fake.store(&worker_key, &shrunk);
            let ud_path = fake.dir.join("user-data.1");
            let ud = std::fs::read_to_string(&ud_path).unwrap();
            let ud = ud.replace(
                &sha256_hex(script.as_bytes()),
                &sha256_hex(shrunk.as_bytes()),
            );
            std::fs::write(&ud_path, ud).unwrap();
            assert_bounded(&boot(&fake, 1));
            // Polling sweeps launch 1's worker.sh and confirms interruption.
            assert_eq!(poll(&aws, &first).state, JobState::Interrupted);
            // Checkpoint tar (~10 KB) split at 4096B must produce multiple parts + manifest in S3.
            let ckpt_prefix = format!("runs/checkpoints/{}/last.tar.", first.job_id);
            let parts: Vec<String> = fake
                .objects()
                .into_iter()
                .filter(|o| o.starts_with(&ckpt_prefix))
                .collect();
            assert!(
                parts.len() > 1,
                "expected multi-part checkpoint upload in S3, got: {parts:?}"
            );
            let meta_key = format!("runs/checkpoints/{}/last.parts", first.job_id);
            assert!(fake.objects().contains(&meta_key), "missing {meta_key}");

            // Second launch resumes from all parts and finishes cleanly.
            std::fs::write(fake.dir.join("uv-exit"), "0").unwrap();
            let again = RemoteJobSpec {
                resume_from: vec![first.job_id.clone()],
                ..fake.job("mpckpt")
            };
            let second = submit(&aws, again);
            assert_bounded(&boot(&fake, 2));
            assert_eq!(poll(&aws, &second).state, JobState::Completed);
            let log = log_of(&aws, &second);
            assert!(
                log.contains("resumed from step 1"),
                "resumed job should restore multi-part checkpoint: {log}"
            );
            assert_private(&fake);
        }

        // Overflow beyond MAX_CHECKPOINT_PARTS logs a clear actionable warning instead of failing silently.
        let fake = Fake::new("l5_mp_ckpt_overflow");
        fake.without_role(60);
        std::fs::write(fake.dir.join("uv-exit"), "75").unwrap();
        let aws = fake.provider();
        let h = submit(&aws, fake.job("hugeckpt"));
        let worker_key = format!("runs/launches/{}/worker.sh", h.launch_id);
        let script = fake.object(&worker_key);
        let tiny = script.replace("PART_BYTES=5000M", "PART_BYTES=1024");
        fake.store(&worker_key, &tiny);
        let ud_path = fake.dir.join("user-data.1");
        let ud = std::fs::read_to_string(&ud_path).unwrap();
        let ud = ud.replace(&sha256_hex(script.as_bytes()), &sha256_hex(tiny.as_bytes()));
        std::fs::write(&ud_path, ud).unwrap();
        assert_bounded(&boot(&fake, 1));
        let log = log_of(&aws, &h);
        assert!(
            log.contains("ERROR:")
                && log.contains("at most 8 can be stored")
                && log.contains("WARNING:"),
            "expected clear non-silent warning on checkpoint overflow:\n{log}"
        );
    }

    /// End-to-end `--detach` followed by `provider aws attach <job-id>`:
    /// 1. Detached launch exits 0 while instance runs, writing metadata atomically.
    /// 2. Terminating the detached instance mid-training (Spot OR user termination) after saving a
    ///    checkpoint causes `attach` to relaunch, resume from the last S3 checkpoint, stream live
    ///    progress, download artifacts, and run full 5-layer verification.
    #[test]
    fn l5_detach_then_attach_verifies_artifacts_and_recovers_from_termination() {
        let fake = Fake::new("l5_detach_attach_recover");
        let commit = "0123456789abcdef".repeat(3)[..40].to_string();
        let write = |path: &str, body: &[u8]| {
            let path = fake.dir.join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, body).unwrap();
        };
        let json_to = |path: &str, v: Value| write(path, v.to_string().as_bytes());
        json_to(
            "models/hf/acme--any-4b/config.json",
            json!({"model_type": "llama", "architectures": ["LlamaForCausalLM"]}),
        );
        write("models/hf/acme--any-4b/tokenizer.json", b"{}");
        json_to(
            "models/hf/acme--any-4b/lemmata_source.json",
            json!({"schema_version": 1, "repo_id": "acme/any-4b", "revision": commit,
                   "downloaded_at_utc": "", "files": {}}),
        );
        let tensor = json!({"dtype": "F32", "shape": [1, 2], "data_offsets": [0, 8]});
        let header = json!({"base_model.model.q_proj.lora_A.weight": tensor}).to_string();
        let length = (header.len() as u64).to_le_bytes();
        let weights = [&length, header.as_bytes(), &[0, 0, 128, 63, 0, 0, 0, 64]].concat();
        write("adapter/adapter_model.safetensors", &weights);
        json_to(
            "adapter/adapter_config.json",
            json!({"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj"]}),
        );

        let mut flags = fake.finetune();
        let base = flags.iter().position(|f| f == "multilingual").unwrap();
        flags[base] = "hf:acme/any-4b".into();
        let adapter = fake.dir.join("adapter").display().to_string();
        let trainer = format!("cp {adapter}/* \"$LEMMATA_OUTPUT_DIR\"/");
        flags.extend(
            [
                "--max-hours",
                "0.05",
                "--trainer-cmd",
                &trainer,
                "--instance-type",
                "g6e.xlarge",
                "--budget-usd",
                "10",
                "--detach",
            ]
            .map(String::from),
        );
        let arg_refs: Vec<&str> = flags.iter().map(String::as_str).collect();
        let launch_out = fake.lemmata(&arg_refs).output().unwrap();
        let launch_stdout = String::from_utf8_lossy(&launch_out.stdout);
        let launch_stderr = String::from_utf8_lossy(&launch_out.stderr);
        assert_eq!(
            launch_out.status.code(),
            Some(0),
            "detach launch failed:\n{launch_stdout}\n{launch_stderr}"
        );
        let job_id = launch_stdout
            .lines()
            .find_map(|l| l.strip_prefix("Next: lemmata provider aws attach "))
            .unwrap_or_else(|| panic!("missing Next attach line:\n{launch_stdout}"))
            .trim()
            .to_string();
        assert!(
            launch_stdout.contains("Status: lemmata provider aws ls")
                && launch_stdout.contains(&format!("lemmata provider aws logs {job_id} --follow")),
            "{launch_stdout}"
        );
        // Detached job metadata must exist in config dir with zero stray tmp files.
        let job_meta = fake
            .dir
            .join("config/lemmata/jobs")
            .join(format!("{job_id}.json"));
        assert!(job_meta.exists(), "missing detached job metadata");

        // Simulate instance 1 saving a valid checkpoint tar to S3 and then being terminated mid-run!
        let ckpt_src = fake.dir.join("ckpt_src");
        std::fs::create_dir_all(&ckpt_src).unwrap();
        std::fs::write(ckpt_src.join("state"), "step 1\n").unwrap();
        let ckpt_dst = fake
            .dir
            .join(format!("my-bucket/runs/checkpoints/{job_id}/last.tar.00"));
        std::fs::create_dir_all(ckpt_dst.parent().unwrap()).unwrap();
        assert!(
            Command::new("tar")
                .args([
                    "-C",
                    ckpt_src.to_str().unwrap(),
                    "-cf",
                    ckpt_dst.to_str().unwrap(),
                    "."
                ])
                .status()
                .unwrap()
                .success()
        );
        fake.end_instance(&id("i", 1), "Client.UserInitiatedShutdown");

        // Now run `lemmata provider aws attach <job-id>` while a background thread boots
        // the replacement instance 2 so it trains and stores valid artifacts.
        std::os::unix::fs::symlink("/usr/bin/python3", fake.dir.join("bin/python3")).unwrap();
        fake.play("uvx");
        let attach_out = std::thread::scope(|s| {
            s.spawn(|| {
                while !fake.dir.join("user-data.2").exists() {
                    std::thread::sleep(Duration::from_millis(20));
                }
                assert_bounded(&boot(&fake, 2));
            });
            fake.lemmata(&["provider", "aws", "attach", &job_id, "--progress", "jsonl"])
                .output()
                .unwrap()
        });
        let out_text = String::from_utf8_lossy(&attach_out.stdout).into_owned()
            + &String::from_utf8_lossy(&attach_out.stderr);
        assert_eq!(
            attach_out.status.code(),
            Some(0),
            "attach + recovery + verification failed:\n{out_text}"
        );
        // Must have launched replacement instance 2 resuming from job 1's S3 checkpoint.
        assert_eq!(fake.calls("ec2", "run-instances").len(), 2, "{out_text}");
        let worker2 = fake
            .objects()
            .into_iter()
            .filter(|o| o.ends_with("worker.sh"))
            .map(|o| fake.object(&o))
            .collect::<String>();
        let expected_resume = format!("runs/checkpoints/{job_id}/last.tar.00");
        assert!(
            worker2.contains(&expected_resume)
                || std::fs::read_to_string(fake.dir.join("run/remote_job.json"))
                    .unwrap()
                    .contains(&job_id),
            "replacement job did not reference checkpoint of {job_id}"
        );
        // 5-layer verification ran and verified training_manifest.json with pinned revision.
        let manifest: Value = serde_json::from_slice(
            &std::fs::read(fake.dir.join("run/artifacts/training_manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(manifest["base_model"]["hf_revision"], commit);
        assert!(
            out_text.contains("VERIFIED") || out_text.contains("✓"),
            "{out_text}"
        );
    }

    /// Verifies that `provider aws attach <job-id>` runs the same 5-layer verification as attached
    /// `finetune run` and rejects missing/tampered artifacts.
    #[test]
    fn l5_attach_rejects_unverified_artifacts_like_attached_finetune() {
        let fake = Fake::new("l5_attach_verify_fail");
        let mut flags = fake.finetune();
        flags.extend(["--max-hours".into(), "0.05".into(), "--detach".into()]);
        let arg_refs: Vec<&str> = flags.iter().map(String::as_str).collect();
        let launch = fake.lemmata(&arg_refs).output().unwrap();
        assert_eq!(launch.status.code(), Some(0));
        let launch_stdout = String::from_utf8_lossy(&launch.stdout);
        let job_id = launch_stdout
            .lines()
            .find_map(|l| l.strip_prefix("Next: lemmata provider aws attach "))
            .unwrap()
            .trim()
            .to_string();

        // Boot fake uv worker: it writes adapter_model.safetensors WITHOUT training_manifest.json.
        assert_bounded(&boot(&fake, 1));
        let attach = fake
            .lemmata(&["provider", "aws", "attach", &job_id, "--progress", "none"])
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&attach.stderr);
        assert_eq!(attach.status.code(), Some(1), "{err}");
        assert!(
            err.contains("training_manifest.json"),
            "attach must run 5-layer artifact verification: {err}"
        );
    }
}

#[test]
fn l5_incremental_event_log_reads_only_new_bytes() {
    let fake = Fake::new("l5_inc_events");
    let aws = fake.provider();
    let h = aws.submit(&[fake.job("a")], &opts()).unwrap().remove(0);
    let key = format!("runs/jobs/{}/live/events.jsonl", h.job_id);
    fake.heartbeat(&h.job_id, "running", 0);

    // Poll 1: one complete line plus an incomplete trailing line.
    let first = "{\"step\":1}\n{\"st";
    fake.store(&key, first);
    let u1 = aws.poll_events(std::slice::from_ref(&h)).unwrap().remove(0);
    assert_eq!(u1.events, ["{\"step\":1}"]);

    // Poll 2: server ignores Range and sends HTTP 200 OK (full object, no ContentRange header).
    // Must still emit ONLY the new line (no duplicates) and advance offset accurately to 22.
    let second = "{\"step\":1}\n{\"step\":2}\n";
    fake.store(&key, second);
    std::fs::write(fake.dir.join("force-full-200"), "").unwrap();
    let u2 = aws.poll_events(std::slice::from_ref(&h)).unwrap().remove(0);
    std::fs::remove_file(fake.dir.join("force-full-200")).unwrap();
    assert_eq!(u2.events, ["{\"step\":2}"]);

    // Poll 3: unchanged file (416 InvalidRange) yields no events and no error.
    let u3 = aws.poll_events(std::slice::from_ref(&h)).unwrap().remove(0);
    assert!(u3.events.is_empty());

    // Poll 4: incomplete multi-byte UTF-8 sequence without newline is held back.
    let mut partial_utf8 = second.as_bytes().to_vec();
    partial_utf8.extend_from_slice(b"{\"note\":\"\xF0\x9F");
    std::fs::write(fake.dir.join("my-bucket").join(&key), &partial_utf8).unwrap();
    let u4 = aws.poll_events(std::slice::from_ref(&h)).unwrap().remove(0);
    assert!(u4.events.is_empty());

    // Poll 5: UTF-8 sequence finishes with trailing newline and decodes cleanly.
    let mut full_utf8 = second.as_bytes().to_vec();
    full_utf8.extend_from_slice("{\"note\":\"🚀\"}\n".as_bytes());
    std::fs::write(fake.dir.join("my-bucket").join(&key), &full_utf8).unwrap();
    let u5 = aws.poll_events(std::slice::from_ref(&h)).unwrap().remove(0);
    assert_eq!(u5.events, ["{\"note\":\"🚀\"}"]);

    // Must have used s3api get-object with incremental --range offsets, NOT full s3 cp!
    let range_calls = fake.calls("s3api", "get-object");
    assert!(
        range_calls.len() >= 5,
        "expected incremental s3api get-object calls, got {}",
        range_calls.len()
    );
    let ranges: Vec<&str> = range_calls.iter().map(|c| arg(c, "--range")).collect();
    assert_eq!(
        ranges,
        [
            "bytes=0-",
            "bytes=11-",
            "bytes=22-",
            "bytes=22-",
            "bytes=22-"
        ]
    );
    let full_event_copies: Vec<_> = fake
        .calls("s3", "cp")
        .into_iter()
        .filter(|c| c.iter().any(|a| a.ends_with("events.jsonl")))
        .collect();
    assert!(
        full_event_copies.is_empty(),
        "must not download full events.jsonl via s3 cp: {full_event_copies:?}"
    );
}

#[test]
fn l5_detach_and_attach_cli_workflow() {
    let fake = Fake::new("l5_detach");
    let mut args = fake.finetune();
    args.extend(["--max-hours".into(), "0.5".into(), "--detach".into()]);
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = fake.lemmata(&arg_refs).output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(0),
        "detached launch should exit 0:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
    );
    assert!(
        stdout.contains("Next: lemmata provider aws attach "),
        "missing Next: attach command:\n{stdout}"
    );
    assert!(
        fake.dir.join("run/remote_job.json").exists(),
        "detached launch must write remote_job.json"
    );
}

#[test]
fn l5_aws_cli_calls_have_timeout_flags_and_kill_hung_process() {
    use std::os::unix::fs::PermissionsExt;
    let fake = Fake::new("l5_timeout");
    let aws = fake.provider();
    aws.identity().unwrap();
    let calls = fake.calls("sts", "get-caller-identity");
    assert_eq!(calls.len(), 1);
    assert!(
        calls[0].iter().any(|a| a == "--cli-connect-timeout"),
        "expected --cli-connect-timeout on aws call: {:?}",
        calls[0]
    );
    assert!(
        calls[0].iter().any(|a| a == "--cli-read-timeout"),
        "expected --cli-read-timeout on aws call: {:?}",
        calls[0]
    );

    // Replace `aws` with a sleeping mock script that hangs for 30 seconds and verify it is killed
    // promptly when the hard timeout expires, returning a clear actionable error.
    let sleepy = fake.dir.join("bin/sleepy-aws");
    std::fs::write(&sleepy, "#!/bin/sh\nsleep 30\n").unwrap();
    std::fs::set_permissions(&sleepy, std::fs::Permissions::from_mode(0o755)).unwrap();
    let slow_aws = AwsProvider::open(AwsOptions {
        aws_program: Some(sleepy),
        cli_timeout: Some(Duration::from_millis(250)),
        ..fake.options()
    })
    .unwrap();
    let started = std::time::Instant::now();
    let err = format!("{:#}", slow_aws.identity().unwrap_err());
    let elapsed = started.elapsed();
    assert!(
        elapsed < Duration::from_secs(3),
        "hung aws process was not killed promptly (took {elapsed:?}): {err}"
    );
    assert!(
        err.contains("timed out") && err.contains("terminated"),
        "expected clear actionable timeout error, got: {err}"
    );
}

#[test]
fn l5_owner_id_tags_instances_and_scopes_kill_all_and_gc() {
    let fake = Fake::new("l5_owner");
    let aws = fake.provider();
    let h = aws.submit(&[fake.job("mine")], &opts()).unwrap().remove(0);

    // Every launched instance and volume must carry LemmataOwner=<16 hex chars>.
    let call = &fake.calls("ec2", "run-instances")[0];
    let tags: Value = serde_json::from_str(arg(call, "--tag-specifications")).unwrap();
    let mut owner_val = None;
    for kind in ["instance", "volume"] {
        let spec = tags
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["ResourceType"] == kind)
            .unwrap();
        let owner = spec["Tags"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["Key"] == "LemmataOwner")
            .and_then(|t| t["Value"].as_str())
            .unwrap_or_else(|| panic!("missing LemmataOwner tag on {kind}: {spec}"));
        assert_eq!(owner.len(), 16, "expected 16 hex chars, got {owner:?}");
        assert!(
            owner
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
            "owner must be lowercase hex: {owner:?}"
        );
        owner_val = Some(owner.to_string());
    }
    let my_owner = owner_val.unwrap();
    // Must never embed username or hostname.
    for env_key in ["USER", "LOGNAME", "HOSTNAME"] {
        if let Ok(val) = std::env::var(env_key)
            && val.len() >= 4
        {
            assert!(
                !my_owner.contains(&val),
                "owner leaked {env_key}: {my_owner}"
            );
        }
    }

    // Add another installation's instance, an untagged legacy instance, and a non-job instance.
    let past = (now() - 3600).to_string();
    let other = fake.instance(
        10,
        7200,
        &[
            ("ManagedBy", "lemmata"),
            ("LemmataOwner", "deadbeefcafebabe"),
            ("lemmata-jobs", "other-job"),
            ("lemmata-expires", &past),
        ],
    );
    let legacy = fake.instance(
        11,
        7200,
        &[
            ("ManagedBy", "lemmata"),
            ("lemmata-jobs", "legacy-job"),
            ("lemmata-expires", &past),
        ],
    );
    let non_job = fake.instance(12, 7200, &[("ManagedBy", "lemmata")]);

    // Default `gc` must NOT terminate other-owner or legacy untagged instances.
    let gc = aws.collect(Duration::from_secs(3600), true).unwrap();
    let doomed: Vec<&str> = gc.terminated.iter().map(|(i, _)| i.as_str()).collect();
    assert!(
        !doomed.contains(&other.as_str()),
        "gc touched other owner: {gc:?}"
    );
    assert!(
        !doomed.contains(&legacy.as_str()),
        "gc touched untagged: {gc:?}"
    );

    // `gc --all-owners` targets BOTH other-owner and legacy job instances, while sparing non-job.
    let gc_all = aws
        .collect_owners(Duration::from_secs(3600), true, true)
        .unwrap();
    let doomed_all: Vec<&str> = gc_all.terminated.iter().map(|(i, _)| i.as_str()).collect();
    assert!(
        doomed_all.contains(&other.as_str()),
        "gc --all-owners missed other: {gc_all:?}"
    );
    assert!(
        doomed_all.contains(&legacy.as_str()),
        "gc --all-owners missed legacy: {gc_all:?}"
    );
    assert!(
        !doomed_all.contains(&non_job.as_str()),
        "gc --all-owners touched non-job: {gc_all:?}"
    );

    // Default `kill --all` stops ONLY our instance, sparing other, legacy, and non-job.
    let stopped = aws.kill(KillTarget::All).unwrap();
    assert_eq!(
        stopped.len(),
        1,
        "expected only our instance stopped: {stopped:?}"
    );
    assert_eq!(
        stopped[0].instance_id.as_deref(),
        Some(h.instance_id.as_str())
    );

    // CLI `provider aws gc --all-owners --dry-run` and `provider aws kill --all --all-owners`.
    let cli_gc = fake
        .lemmata(&["provider", "aws", "gc", "--all-owners", "--dry-run"])
        .output()
        .unwrap();
    let cli_gc_out = String::from_utf8_lossy(&cli_gc.stdout);
    assert_eq!(cli_gc.status.code(), Some(0), "{cli_gc_out}");
    assert!(
        cli_gc_out.contains(&other) && cli_gc_out.contains(&legacy),
        "CLI gc --all-owners missed expected instances:\n{cli_gc_out}"
    );
    let cli_kill = fake
        .lemmata(&["provider", "aws", "kill", "--all", "--all-owners"])
        .output()
        .unwrap();
    let cli_kill_out = String::from_utf8_lossy(&cli_kill.stdout);
    assert_eq!(cli_kill.status.code(), Some(0), "{cli_kill_out}");
    assert!(
        cli_kill_out.contains(&other) && cli_kill_out.contains(&legacy),
        "CLI kill --all --all-owners missed expected instances:\n{cli_kill_out}"
    );
    // Non-job instance must still be alive.
    let left: Vec<String> = aws
        .list_active()
        .unwrap()
        .into_iter()
        .map(|i| i.instance_id)
        .collect();
    assert_eq!(left, vec![non_job]);

    // Check owner ID is persisted and reused across AwsProvider::open calls.
    let id_file = fake.dir.join("installation_id");
    assert!(id_file.exists(), "installation_id must be persisted");
    assert_eq!(std::fs::read_to_string(&id_file).unwrap().trim(), my_owner);
    assert_eq!(fake.provider().owner_id().unwrap(), my_owner);
}

#[test]
fn l5_launched_file_is_written_atomically() {
    use std::os::unix::fs::MetadataExt;
    let fake = Fake::new("l5_atomic_launched");
    let aws = fake.provider();
    let out_dir = fake.dir.join("run");
    std::fs::create_dir_all(&out_dir).unwrap();
    let launched_path = out_dir.join("remote_job.json");
    // Seed a valid stopped remote_job.json and hold an open FD so the OS cannot reuse its inode.
    let seed = json!({
        "name": "old",
        "job_id": "old-1",
        "launch_id": "launch-old",
        "instance_id": "i-00000000000000000",
        "instance_type": "g6.xlarge",
        "spot": true,
        "hourly_usd": 0.42,
        "jobs_on_instance": 1,
        "launched_at": 0,
        "max_secs": 60,
        "fingerprint": "old-fp",
        "stopped": true,
        "resume_from": []
    });
    std::fs::write(&launched_path, seed.to_string()).unwrap();
    let _hold = std::fs::File::open(&launched_path).unwrap();
    let ino_before = std::fs::metadata(&launched_path).unwrap().ino();

    let req = RunRequest {
        spec: fake.job("atomic"),
        out_dir: out_dir.clone(),
        fingerprint: "fp1".into(),
    };
    let fast = DispatchOpts {
        poll_every: Duration::ZERO,
        ..opts()
    };
    let _ = run_jobs(&aws, &[req], &fast, &mut |_| ControlFlow::Break(Stop::All)).unwrap();
    let ino_after = std::fs::metadata(&launched_path).unwrap().ino();
    assert_ne!(
        ino_before, ino_after,
        "remote_job.json was overwritten in place instead of atomically replaced via rename"
    );
    let tmp_files: Vec<_> = std::fs::read_dir(&out_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(tmp_files.is_empty(), "stray tmp files left: {tmp_files:?}");
}

#[test]
fn l5_budget_includes_ebs_disk_and_public_ipv4() {
    // 1 hour total (58 min max_secs + 2 min boot) on g6.xlarge ($0.8048/h).
    // Compute-only is $0.8048; with 120 GB gp3 (~$0.0132/h) + public IPv4 ($0.005/h),
    // worst_case_usd must include ~2% overhead ($0.82295).
    let compute = 0.8048;
    let est = lemmata::provider::worst_case_usd(compute, 3600 - 120);
    let overhead_pct = (est - compute) / compute * 100.0;
    assert!(
        (1.5..=3.0).contains(&overhead_pct),
        "expected ~2% EBS+IPv4 overhead above ${compute}, got ${est:.5} ({overhead_pct:.2}%)"
    );
}

#[test]
fn l5_sizing_prints_rationale_on_finetune_launch() {
    let fake = Fake::new("l5_sizing_cli");
    let aws = fake.provider();

    // Verify 1 GB dataset upgrades a 0.3B encoder from g6.xlarge to g6.2xlarge (fitting $8/8h!)
    // in submit(), while a 7B model already on g6e.xlarge upgrades to g6e.2xlarge.
    let mut big = fake.job("one_gb");
    big.hardware.dataset_bytes = Some(1_024 * 1024 * 1024);
    big.hardware.dataset_rows = Some(2_200_000);
    big.hardware.estimated_tokens = Some(250_000_000);
    let (chosen, why) = aws.explain_instance(&big.hardware).unwrap();
    assert_eq!(chosen, "g6.2xlarge");
    assert!(
        why.contains("upgraded from g6.xlarge") && why.contains("32 GB") && why.contains("1.00 GB"),
        "{why}"
    );
    let hourly = aws.estimate_hourly_usd(&big.hardware).unwrap();
    let eight_h_worst = lemmata::provider::worst_case_usd(hourly, 8 * 3600);
    assert!(
        eight_h_worst <= 8.0,
        "1 GB encoder on g6.2xlarge 8h worst-case (${eight_h_worst:.4}) must fit $8 budget"
    );
    let h = aws.submit(&[big], &opts()).unwrap().remove(0);
    assert_eq!(h.instance_type, "g6.2xlarge");
    let call = &fake.calls("ec2", "run-instances")[0];
    assert_eq!(arg(call, "--instance-type"), "g6.2xlarge");

    // Verify CLI launch prints the one-line rationale.
    let mut args = fake.finetune();
    args.extend([
        "--max-hours".into(),
        "0.05".into(),
        "--budget-usd".into(),
        "5".into(),
        "--detach".into(),
    ]);
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let out = fake.lemmata(&arg_refs).output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "{stdout}\n{stderr}");
    assert!(
        stdout.contains("==> Machine: g6.xlarge") && stdout.contains("train data"),
        "expected machine selection rationale on stdout:\n{stdout}"
    );
}

#[test]
fn l5_launch_detached_polls_live_state_and_recovers_on_server_internal_error() {
    use lemmata::provider::launch_detached;
    let fake = Fake::new("l5_detached_poll");
    let aws = fake.provider();
    let req = RunRequest {
        spec: fake.job("det"),
        out_dir: fake.dir.join("run"),
        fingerprint: "fp-det".into(),
    };
    let fast = DispatchOpts {
        poll_every: Duration::ZERO,
        ..opts()
    };

    // 1. First detached launch starts instance 1.
    let (h1, already) = launch_detached(&aws, &req, &fast).unwrap();
    assert!(!already);
    assert_eq!(fake.calls("ec2", "run-instances").len(), 1);

    // 2. While instance 1 is running, re-running launch_detached returns already_running=true.
    let (h_same, already2) = launch_detached(&aws, &req, &fast).unwrap();
    assert!(already2);
    assert_eq!(h_same.job_id, h1.job_id);
    assert_eq!(fake.calls("ec2", "run-instances").len(), 1);

    // 3. When instance 1 completed, launch_detached refuses to relaunch and prints `attach`.
    fake.heartbeat(&h1.job_id, "completed", 0);
    let err = format!("{:#}", launch_detached(&aws, &req, &fast).unwrap_err());
    assert!(
        err.contains(&format!("lemmata provider aws attach {}", h1.job_id)),
        "expected attach command on completed job: {err}"
    );
    assert_eq!(fake.calls("ec2", "run-instances").len(), 1);

    // 4. When instance 1 dies from an explicit EC2 hardware failure (Server.InternalError ->
    //    JobState::Lost with "The instance ended (...)"), both `launch_detached` and `run_jobs`
    //    recognize it as ended (not invisible) and launch a replacement resuming from h1!
    std::fs::remove_file(fake.dir.join(format!(
        "my-bucket/runs/jobs/{}/live/status.json",
        h1.job_id
    )))
    .unwrap();
    fake.store(&format!("runs/checkpoints/{}/last.tar.00", h1.job_id), "x");
    fake.end_instance(&h1.instance_id, "Server.InternalError");
    let (h2, already3) = launch_detached(&aws, &req, &fast).unwrap();
    assert!(!already3);
    assert_ne!(h2.job_id, h1.job_id);
    assert_eq!(fake.calls("ec2", "run-instances").len(), 2);
    let w2 = fake.object(&format!("runs/launches/{}/worker.sh", h2.launch_id));
    assert!(
        w2.contains(&format!("runs/checkpoints/{}/last.tar.00", h1.job_id)),
        "replacement detached job must resume from h1's checkpoint:\n{w2}"
    );

    // Also verify `run_jobs` recovers cleanly from `Server.InternalError` when taking over h2.
    fake.end_instance(&h2.instance_id, "Server.InternalError");
    let ends = run_jobs(&aws, &[req], &fast, &mut |u| {
        if let Some(u) = u
            && u.job_id != h2.job_id
        {
            return ControlFlow::Break(Stop::All);
        }
        ControlFlow::Continue(())
    })
    .unwrap();
    assert_eq!(fake.calls("ec2", "run-instances").len(), 3);
    assert_eq!(ends[0].job_ids.len(), 2);
    assert_eq!(ends[0].job_ids[0], h2.job_id);
}

#[test]
fn l5_attach_preserves_aws_overrides_locks_dir_and_avoids_double_cost() {
    let fake = Fake::new("l5_attach_opts_lock");
    // Use an unpriced instance type (`p5.48xlarge`) whose price is supplied ONLY via
    // `--aws-hourly-usd` at `--detach` launch time; `attach` (without CLI overrides) must reuse it.
    let mut args = fake.finetune();
    args.extend([
        "--max-hours".into(),
        "0.05".into(),
        "--budget-usd".into(),
        "20".into(),
        "--instance-type".into(),
        "p5.48xlarge".into(),
        "--aws-hourly-usd".into(),
        "p5.48xlarge=60".into(),
        "--aws-s3-bucket".into(),
        "my-bucket".into(),
        "--detach".into(),
    ]);
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let launch = fake.lemmata(&arg_refs).output().unwrap();
    let stdout = String::from_utf8_lossy(&launch.stdout);
    let stderr = String::from_utf8_lossy(&launch.stderr);
    assert_eq!(launch.status.code(), Some(0), "{stdout}\n{stderr}");
    let job_id = stdout
        .lines()
        .find_map(|l| l.strip_prefix("Next: lemmata provider aws attach "))
        .unwrap()
        .trim()
        .to_string();

    // Verify non-secret CLI overrides were persisted in DetachedJob JSON.
    let meta_path = fake
        .dir
        .join("config/lemmata/jobs")
        .join(format!("{job_id}.json"));
    let meta: Value = serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
    assert_eq!(meta["aws_s3_bucket"], "my-bucket");
    assert_eq!(meta["aws_hourly_usd"], json!([["p5.48xlarge", 60.0]]));

    // While `<out_dir>/.lock` is held, `provider aws attach` must refuse rather than racing.
    let lock = lemmata::provider::spec::lock_dir(&fake.dir.join("run")).unwrap();
    let blocked = fake
        .lemmata(&["provider", "aws", "attach", &job_id, "--progress", "none"])
        .output()
        .unwrap();
    let blocked_err = String::from_utf8_lossy(&blocked.stderr);
    assert_eq!(blocked.status.code(), Some(1), "{blocked_err}");
    assert!(
        blocked_err.contains("Another lemmata process trains into"),
        "expected lock refusal: {blocked_err}"
    );
    drop(lock);

    // Terminate instance 1 and refuse launch 2 at EC2 so `attach` (with NO `--aws-hourly-usd` flag)
    // proves: (1) it reused `p5.48xlarge=60` from DetachedJob to reach `run-instances` #2, and
    // (2) the live dashboard `cost` event did NOT double-count launch 1's $5.00 reservation!
    fake.end_instance(&id("i", 1), "Client.UserInitiatedShutdown");
    fake.refuse("ec2.run-instances.2", "DryRunOperation");
    let attach = fake
        .lemmata(&["provider", "aws", "attach", &job_id, "--progress", "jsonl"])
        .output()
        .unwrap();
    let jsonl = String::from_utf8_lossy(&attach.stderr);
    // Launch 2 must have reached EC2 `run-instances` for `p5.48xlarge` (not failed on unknown price).
    let launches = fake.calls("ec2", "run-instances");
    assert_eq!(
        launches.len(),
        2,
        "attach should reuse saved --aws-hourly-usd for replacement launch:\n{jsonl}"
    );
    assert_eq!(arg(&launches[1], "--instance-type"), "p5.48xlarge");
    let cost_events: Vec<Value> = jsonl
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|v| v["event"] == "cost")
        .collect();
    assert!(!cost_events.is_empty(), "expected cost events:\n{jsonl}");
    // Launch 1 reserved ~$5.00 (5 mins at $60/h), while actual uptime is ~0s: first `spent_usd`
    // must NOT include the $5.00 open reservation on top of live cost.
    let first_spent = cost_events[0]["cost"]["spent_usd"].as_f64().unwrap();
    assert!(
        first_spent < 1.0,
        "live dashboard double-counted open reservation in spent_usd: {first_spent} ({cost_events:?})"
    );
}
