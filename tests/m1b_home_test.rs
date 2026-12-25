//! The model home: where lemmata looks for a checkpoint, and the files that it never writes to.

use std::collections::HashMap;
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

use candle_core::{DType, Device, Tensor};
use lemmata::engine::{
    CalibratedAgentConfig, LayaClassifier, file_sha256_hex, fingerprint,
    save_checkpoint_calibration_at,
};
use lemmata::model::{
    Checkpoint, Downloader, HfCli, HfRepo, ModelSpec, TRAINING_MANIFEST_VERSION,
    merge_adapter_to_dir, safetensors_header_sha256,
};
use serde_json::{Value, json};

const SCHEMA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/schema/questions.json");

/// A user with a home and a working directory of their own.
struct Host(PathBuf);

impl Host {
    fn new(test: &str) -> Self {
        let root = std::env::temp_dir().join(format!("lemmata_home_{test}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for dir in ["home", "work"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        Self(root)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// Run a lemmata command on the mock backend.
    fn run(&self, env: &[(&str, &Path)], args: &[&str]) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_lemmata"));
        for name in ["LEMMATA_MODELS_DIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME"] {
            cmd.env_remove(name);
        }
        cmd.env("HOME", self.path("home"))
            .env("LEMMATA_BACKEND", "mock")
            .envs(env.iter().copied())
            .args(args)
            .current_dir(self.path("work"))
            .output()
            .unwrap()
    }

    /// The output of a lemmata command, or its error message.
    fn lemmata(&self, env: &[(&str, &Path)], args: &[&str]) -> Result<String, String> {
        let out = self.run(env, args);
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        match out.status.success() {
            true => Ok(text(&out.stdout)),
            false => Err(text(&out.stderr)),
        }
    }

    fn json(&self, env: &[(&str, &Path)], args: &[&str]) -> Value {
        serde_json::from_str(&self.lemmata(env, args).unwrap()).unwrap()
    }

    /// How sure the model is of each department for one text. The latency beside it always differs.
    fn probabilities(&self, env: &[(&str, &Path)], model: &[&str]) -> Value {
        let text = ["classify", "--text", "Refund my invoice", "-s", SCHEMA];
        let out = self.json(env, &[&text[..], &["--format", "json"], model].concat());
        let answer = &out[0][1]["answers"]["department"]["probabilities"];
        assert!(answer.is_object(), "{out}");
        answer.clone()
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap()
}

/// What an installed Laya checkpoint has, with one empty tensor of this name.
fn laya(dir: &Path, tensor: &str) {
    for file in ["rl_agent_config.json", "tokenizer/tokenizer.json"] {
        write(&dir.join(file), "{}");
    }
    write(&dir.join("encoder/config.json"), r#"{"vocab_size": 32}"#);
    let header =
        json!({tensor: {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]}}).to_string();
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend(header.as_bytes());
    std::fs::write(dir.join("model.safetensors"), weights).unwrap();
}

/// A rank-1 adapter of the 2x2 tensor `x.weight`.
fn adapter(dir: &Path) {
    let config = r#"{"peft_type": "LORA", "r": 1, "lora_alpha": 1.0}"#;
    write(&dir.join("adapter_config.json"), config);
    let ones = |shape: (usize, usize)| Tensor::ones(shape, DType::F32, &Device::Cpu).unwrap();
    let tensors = HashMap::from([
        ("base_model.model.x.lora_A.weight", ones((1, 2))),
        ("base_model.model.x.lora_B.weight", ones((2, 1))),
    ]);
    candle_core::safetensors::save(&tensors, dir.join("adapter_model.safetensors")).unwrap();
}

#[test]
fn a_checkpoint_comes_from_the_first_home_that_has_it() {
    let host = Host::new("order");
    let cache = host.path("home/.cache/lemmata/models");
    let (local, shared) = (PathBuf::from("models"), host.path("shared"));
    // Where lemmata looks for these checkpoints, and whether they are installed.
    let find = |env: &[(&str, &Path)], want: &[(&str, &str, PathBuf, bool)]| {
        let list = host.json(env, &["models", "list", "--json"]);
        let models = list["models"].as_array().unwrap();
        for (name, repo, dir, installed) in want {
            let model = models.iter().find(|m| m["repo_id"] == *repo).unwrap();
            assert_eq!(model["installed"], *installed, "{env:?} {model}");
            if *installed {
                assert_eq!(model["path"], dir.to_str().unwrap(), "{env:?} {model}");
            } else {
                let out = host.run(env, &["models", "inspect", name, "--json"]);
                if let Ok(ins) = serde_json::from_slice::<Value>(&out.stdout) {
                    assert_eq!(ins["path"], dir.to_str().unwrap(), "{env:?} {ins}");
                } else {
                    let err = String::from_utf8_lossy(&out.stderr);
                    assert!(
                        err.contains(&format!("{name} is not in {}.", dir.display())),
                        "{env:?} {name}: {err}"
                    );
                }
            }
        }
    };
    let (en, en_repo) = ("laya", "convaiinnovations/laya");
    let (multi, multi_repo) = ("laya/multilingual", "convaiinnovations/laya-multilingual");
    let (euro, euro_repo) = ("eurobert", "EuroBERT/EuroBERT-210m");

    // Nothing is installed, so this is where a download goes.
    find(
        &[],
        &[
            ("english", en_repo, cache.join(en), false),
            ("multilingual", multi_repo, cache.join(multi), false),
        ],
    );
    laya(&cache.join(en), "x");
    laya(&cache.join(multi), "x");
    // `./models` has `multilingual` and not `english`, whose directory is its parent. It also has
    // the start of a download, which can go on there.
    let work = host.path("work/models");
    laya(&work.join(multi), "x");
    write(&work.join(euro).join("config.json"), "{}");
    find(
        &[],
        &[
            ("english", en_repo, cache.join(en), true),
            ("multilingual", multi_repo, local.join(multi), true),
            ("eurobert", euro_repo, local.join(euro), false),
        ],
    );
    // A complete copy goes first.
    for file in ["config.json", "model.safetensors"] {
        write(&cache.join(euro).join(file), "{}");
    }
    find(&[], &[("eurobert", euro_repo, cache.join(euro), true)]);

    // A directory that the user names is the only home.
    laya(&shared.join(en), "x");
    let named: [(&str, &Path); 1] = [("LEMMATA_MODELS_DIR", &shared)];
    find(
        &named,
        &[
            ("english", en_repo, shared.join(en), true),
            ("multilingual", multi_repo, shared.join(multi), false),
        ],
    );
    let xdg = host.path("xdg");
    let moved = xdg.join("lemmata/models").join(en);
    find(
        &[("XDG_CACHE_HOME", &xdg)],
        &[
            ("english", en_repo, moved, false),
            ("multilingual", multi_repo, local.join(multi), true),
        ],
    );

    // `--models-dir` goes before the variable.
    let flag = host.path("flag");
    let args = [
        "models",
        "list",
        "--json",
        "--models-dir",
        flag.to_str().unwrap(),
    ];
    let list = host.json(&named, &args);
    assert_eq!(list["model_directories"], json!([flag.to_str().unwrap()]));
    let inspect_err = host
        .lemmata(
            &named,
            &[
                "models",
                "inspect",
                "english",
                "--models-dir",
                flag.to_str().unwrap(),
            ],
        )
        .unwrap_err();
    assert!(
        inspect_err.contains(&format!("english is not in {}.", flag.join(en).display())),
        "{inspect_err}"
    );

    // A path is not looked up.
    let path = local.join(multi);
    let info = host.json(
        &named,
        &["models", "inspect", "--json", path.to_str().unwrap()],
    );
    assert_eq!(info["path"], path.to_str().unwrap());

    // The inventory has each model once, where lemmata reads it.
    laya(&cache.join("hf/acme--enc"), "x");
    write(&work.join("hf/acme--enc/config.json"), "{}");
    for home in [&cache, &work] {
        std::fs::remove_dir_all(home.join(euro)).unwrap();
    }
    let inventory = host.json(&[], &["models", "list", "--json"]);
    let listed: Vec<(&str, &Path)> = inventory["models"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["installed"] == true)
        .map(|m| {
            let dir = Path::new(m["path"].as_str().unwrap());
            (m["repo_id"].as_str().unwrap(), dir)
        })
        .collect();
    let want = [
        (en_repo, cache.join(en)),
        (multi_repo, local.join(multi)),
        ("acme/enc", cache.join("hf/acme--enc")),
    ];
    assert_eq!(
        listed,
        want.each_ref().map(|(id, dir)| (*id, dir.as_path()))
    );
}

#[test]
fn temperatures_come_from_the_directory_of_the_model() {
    let host = Host::new("temperatures");
    let shared = host.path("shared");
    laya(&shared.join("laya"), "x");
    let probabilities = || host.probabilities(&[("LEMMATA_MODELS_DIR", &shared)], &[]);
    let stock = probabilities();
    // This file was read for every `english`, wherever its weights were.
    let flat = r#"{"temperature_by_options": {"choice:3-5": 9.0}}"#;
    write(&host.path("work/models/laya/rl_agent_config.json"), flat);
    assert_eq!(probabilities(), stock);
    write(&shared.join("laya/rl_agent_config.json"), flat);
    let flattened = probabilities();
    assert_ne!(flattened, stock);
    save_checkpoint_calibration_at(&shared.join("laya"), &profile(2.0)).unwrap();
    assert_ne!(probabilities(), flattened);
}

// `calibrate` could not save it, or it changed the files of every project that uses the cache.
#[test]
fn a_model_in_the_hugging_face_cache_is_calibrated_in_the_users_store() {
    let host = Host::new("store");
    let model = host.path("home/.cache/huggingface/hub/models--acme--enc/snapshots/0");
    laya(&model, "x");
    let named = ["-c", model.to_str().unwrap()];
    let before = host.probabilities(&[], &named);
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/data/customer_support.jsonl");
    let calibrate = ["calibrate", "-v", data, "-s", SCHEMA, "--persist-to-model"];
    let few = ["--min-bucket-samples", "2"];
    host.lemmata(&[], &[&calibrate[..], &few, &named].concat())
        .unwrap();
    assert!(!model.join("lemmata_calibration.json").exists());
    let store = host.path("home/.config/lemmata/calibrations");
    assert_eq!(std::fs::read_dir(store).unwrap().count(), 1);
    assert_ne!(host.probabilities(&[], &named), before);
}

// A GPU host got the newest commit of a built-in checkpoint, and looked for a folder that the
// repo of `multilingual` does not have.
#[test]
fn a_gpu_host_trains_on_the_commit_that_was_downloaded() {
    let host = Host::new("pin");
    let shared = host.path("shared");
    laya(&shared.join("laya/multilingual"), "x");
    let commit = "c".repeat(40);
    let record = json!({"schema_version": 1, "repo_id": "convaiinnovations/laya-multilingual",
        "subfolder": "", "revision": commit, "downloaded_at_utc": "", "files": {}});
    let path = shared.join("laya/multilingual/lemmata_source.json");
    write(&path, &record.to_string());
    let row = |id: &str| json!({"id": id, "state": format!("text {id}"), "ground_truth": {"department": "billing"}});
    write(&host.path("work/train.jsonl"), &row("a").to_string());
    write(&host.path("work/val.jsonl"), &row("b").to_string());
    let args = "finetune prepare -c multilingual --train train.jsonl --val val.jsonl --out run -s";
    let args: Vec<&str> = args.split(' ').chain([SCHEMA, "--json"]).collect();
    let prepare = || {
        let warnings = host.json(&[("LEMMATA_MODELS_DIR", &shared)], &args)["warnings"].to_string();
        let bundle = read(&host.path("work/run/bundle/bundle_manifest.json"));
        let base = serde_json::from_str::<Value>(&bundle).unwrap()["base_model"].clone();
        (
            base["hf_revision"].clone(),
            base["local_subdir"].clone(),
            warnings,
        )
    };
    let (revision, folder, warnings) = prepare();
    assert_eq!((revision, folder), (json!(commit), json!("")));
    assert!(!warnings.contains("newest"), "{warnings}");
    // Without a record, `prepare` says that the host takes the newest commit.
    std::fs::remove_file(&path).unwrap();
    let (revision, _, warnings) = prepare();
    assert_eq!(revision, Value::Null);
    assert!(warnings.contains("newest"), "{warnings}");
}

/// A calibration with this temperature for the questions of `SCHEMA`.
fn profile(temperature: f64) -> CalibratedAgentConfig {
    let metadata = json!({"dataset": "d", "samples_evaluated": 1, "raw_mean_ece": 0.1,
        "calibrated_mean_ece": 0.1, "improvement_pct": 0.0, "calibrated_at": ""});
    serde_json::from_value(json!({"checkpoint": "c", "temperature": temperature,
        "temperature_by_options": {"choice:3-5": temperature}, "loss_function": "nll",
        "metadata": metadata}))
    .unwrap()
}

// The Hugging Face cache is shared by every project of the user. A download can leave links to it.
#[test]
fn a_linked_file_is_replaced_and_its_other_name_keeps_the_old_content() {
    let host = Host::new("links");
    let (base, lora, out) = (host.path("base"), host.path("lora"), host.path("out"));
    let x = Tensor::ones((2, 2), DType::F32, &Device::Cpu).unwrap();
    write(&base.join("encoder/config.json"), "encoder of the base");
    write(
        &base.join("tokenizer/tokenizer.json"),
        "tokenizer of the base",
    );
    write(&base.join("tokenizer.json"), "of the base");
    write(&base.join("vocab.json"), "of the base");
    candle_core::safetensors::save(
        &HashMap::from([("x.weight", x)]),
        base.join("model.safetensors"),
    )
    .unwrap();
    adapter(&lora);

    let hub = host.path("hub/models--acme--enc");
    let (blob, snapshot) = (hub.join("blobs/0"), hub.join("snapshots/1"));
    write(&blob, "shared");
    write(&snapshot.join("tokenizer/tokenizer.json"), "shared");
    std::fs::create_dir_all(out.join("encoder")).unwrap();
    for name in ["model.safetensors", "tokenizer.json", "encoder/config.json"] {
        std::fs::hard_link(&blob, out.join(name)).unwrap();
    }
    symlink(&blob, out.join("vocab.json")).unwrap();
    symlink(snapshot.join("tokenizer"), out.join("tokenizer")).unwrap();
    merge_adapter_to_dir(&base, &lora, &out, false).unwrap();
    for name in [
        "tokenizer.json",
        "vocab.json",
        "encoder/config.json",
        "tokenizer/tokenizer.json",
    ] {
        assert_eq!(read(&out.join(name)), read(&base.join(name)), "{name}");
    }

    let profile_path = out.join("lemmata_calibration.json");
    std::fs::hard_link(&blob, &profile_path).unwrap();
    save_checkpoint_calibration_at(&out, &profile(2.0)).unwrap();
    assert!(read(&profile_path).contains("temperature"));
    assert_eq!(read(&blob), "shared");
    assert_eq!(read(&snapshot.join("tokenizer/tokenizer.json")), "shared");

    // Nor into the cache itself, also by another name.
    symlink(&snapshot, host.path("link")).unwrap();
    for dir in [snapshot.join("merged"), host.path("link/merged")] {
        let err = merge_adapter_to_dir(&base, &lora, &dir, false).unwrap_err();
        assert!(err.to_string().contains("Hugging Face cache"), "{err:#}");
        let hf = HfRepo::parse("hf:acme/enc").unwrap().unwrap();
        let cli = HfCli::named("true");
        let err = Downloader { cli }
            .download_hf(&hf, &dir, false)
            .unwrap_err();
        assert!(err.to_string().contains("Hugging Face cache"), "{err:#}");
        assert!(!dir.exists());
    }
}

// It would name the commit of files that are gone, and `finetune prepare` would pin that one.
#[test]
fn a_download_with_the_hf_cli_drops_the_record_of_the_one_before() {
    let host = Host::new("record");
    let dir = host.path("laya");
    // The repo of `english` also holds `multilingual`.
    let records = ["", "multilingual"].map(|sub| dir.join(sub).join("lemmata_source.json"));
    let cli = || Downloader {
        cli: HfCli::named("true"),
    };
    for dry_run in [true, false] {
        for record in &records {
            write(record, "{}");
        }
        // This CLI downloads nothing, so the check that follows fails.
        let _ = cli().download(Checkpoint::English, Some(&dir), dry_run);
        for record in &records {
            assert_eq!(record.exists(), dry_run, "{}", record.display());
        }
    }
    write(&records[0], "{}");
    let hf = HfRepo::parse("hf:acme/enc").unwrap().unwrap();
    let _ = cli().download_hf(&hf, &dir, false);
    assert!(!records[0].exists());
}

// v0.1.6: an adapter loads only on the base that it was trained on.
#[test]
fn an_adapter_is_checked_against_the_copy_that_is_used() {
    let host = Host::new("two_homes");
    let (local, shared, lora) = (
        host.path("work/models"),
        host.path("shared"),
        host.path("lora"),
    );
    laya(&local.join("laya"), "x");
    laya(&shared.join("laya"), "another revision");
    adapter(&lora);
    let header = safetensors_header_sha256(&local.join("laya/model.safetensors")).unwrap();
    let manifest = json!({"manifest_version": TRAINING_MANIFEST_VERSION, "run_id": "ft_x",
        "status": "completed", "method": {"mode": "lora"},
        "base_model": {"checkpoint_slug": "english", "repo_id": "convaiinnovations/laya",
            "remote_base_header_sha256": header}});
    write(&lora.join("training_manifest.json"), &manifest.to_string());

    let args = [
        "classify",
        "-s",
        SCHEMA,
        "--text",
        "hi",
        "--adapter",
        lora.to_str().unwrap(),
    ];
    host.lemmata(&[], &args).unwrap();
    let err = host
        .lemmata(&[("LEMMATA_MODELS_DIR", &shared)], &args)
        .unwrap_err();
    let used = shared.join("laya/model.safetensors");
    assert!(err.contains("was trained on a base with"), "{err}");
    assert!(err.contains(used.to_str().unwrap()), "{err}");
}

// Only the header of the base was compared, and a retrained base has the header of the old one.
#[test]
fn an_adapter_is_refused_on_retrained_weights_with_the_header_of_its_base() {
    let host = Host::new("retrained");
    let (base, lora) = (host.path("base"), host.path("lora"));
    adapter(&lora);
    install(&base, 1.0, true);
    let weights = base.join("model.safetensors");
    let manifest = json!({"manifest_version": TRAINING_MANIFEST_VERSION, "run_id": "ft_x",
        "status": "completed", "method": {"mode": "lora"},
        "trained_as": {"base_sha256": file_sha256_hex(&weights).unwrap()},
        "base_model": {"checkpoint_slug": "english", "repo_id": "convaiinnovations/laya",
            "remote_base_header_sha256": safetensors_header_sha256(&weights).unwrap()}});
    write(&lora.join("training_manifest.json"), &manifest.to_string());
    let on_base = || {
        let adapter = ModelSpec::resolve(base.to_str().unwrap(), Some(&lora));
        adapter.map_err(|e| format!("{e:#}"))
    };
    let refused = || {
        let err = on_base().unwrap_err();
        let says = "was trained on a base with weights SHA-256";
        assert!(err.contains(says), "{err}");
    };
    on_base().unwrap();
    install(&base, 2.0, true);
    refused();
    // The file is newer than the record of the download, so the file itself tells.
    install_over(&base, 1.0);
    on_base().unwrap();
    install_over(&base, 2.0);
    refused();

    // No start reads gigabytes when a download recorded them,
    install(&base, 1.0, true);
    let record = read(&base.join("lemmata_source.json"));
    install(&base, 2.0, false);
    write(&base.join("lemmata_source.json"), &record);
    on_base().unwrap();
    // and else a process reads the same file once. `climb run` read it for each load of an adapter.
    install(&base, 1.0, false);
    on_base().unwrap();
    let read_at = weights.metadata().unwrap().modified().unwrap();
    install(&base, 2.0, false);
    let file = std::fs::File::options().append(true).open(&weights);
    file.unwrap().set_modified(read_at).unwrap();
    on_base().unwrap();
}

// Every check that needs the manifest was skipped, and the model was served.
#[test]
fn a_training_manifest_that_cannot_be_read_is_an_error() {
    let host = Host::new("manifest");
    let (base, lora) = (host.path("base"), host.path("lora"));
    laya(&base, "x.weight");
    adapter(&lora);
    let on_base = || {
        let adapter = ModelSpec::resolve(base.to_str().unwrap(), Some(&lora));
        adapter.map_err(|e| format!("{e:#}"))
    };
    let truncated = r#"{"manifest_version": "lemmata-ft-2026.1", "run_id": "ft"#;
    let mistyped =
        r#"{"manifest_version": "lemmata-ft-2026.1", "run_id": 7, "status": "completed"}"#;
    for bad in [truncated, mistyped] {
        write(&lora.join("training_manifest.json"), bad);
        let err = on_base().unwrap_err();
        assert!(err.contains("Malformed training manifest"), "{err}");
        let out = host.path("merged");
        let err = merge_adapter_to_dir(&base, &lora, &out, false).unwrap_err();
        assert!(
            err.to_string().contains("Malformed training manifest"),
            "{err:#}"
        );
        assert!(!out.exists());

        write(&base.join("training_manifest.json"), bad);
        let err = ModelSpec::resolve(base.to_str().unwrap(), None).unwrap_err();
        assert!(
            err.to_string().contains("Malformed training manifest"),
            "{err:#}"
        );
        std::fs::remove_file(base.join("training_manifest.json")).unwrap();
    }
    // A file of that name from another tool says nothing about this model.
    write(&lora.join("training_manifest.json"), r#"{"epochs": 3}"#);
    on_base().unwrap();
}

/// Install a Laya checkpoint whose weights hold `value`. All of them have one header, as a model
/// and its retrained successor do. A download also records the SHA-256 of its files.
fn install(dir: &Path, value: f32, recorded: bool) {
    laya(dir, "x");
    let weights = dir.join("model.safetensors");
    let tensor = Tensor::new(&[value], &Device::Cpu).unwrap();
    candle_core::safetensors::save(&HashMap::from([("x", tensor)]), &weights).unwrap();
    let record = dir.join("lemmata_source.json");
    let _ = std::fs::remove_file(&record);
    if recorded {
        let files = json!({"model.safetensors": file_sha256_hex(&weights).unwrap()});
        let source = json!({"schema_version": 1, "repo_id": "convaiinnovations/laya",
            "revision": "c".repeat(40), "downloaded_at_utc": "", "files": files});
        write(&record, &source.to_string());
    }
}

// Only the header of the weights counted, and a retrained model has the header of the old one. So
// `--cache` gave the answers of the old weights, and a probe that was fitted on them still loaded.
#[test]
fn new_weights_with_the_old_header_are_another_model() {
    let host = Host::new("weights");
    let dir = host.path("m");
    let spec = ModelSpec {
        family: Checkpoint::English,
        model_dir: Some(dir.clone()),
        adapter_dir: None,
        remote: None,
    };
    // What a probe, a policy, and the answer cache keep of the model.
    let ids = || {
        [
            spec.portable_fingerprint().unwrap(),
            spec.display_model_id(),
            fingerprint(&LayaClassifier::with_model_spec(&spec)).unwrap(),
        ]
    };
    let still_valid = |ids: &[String; 3]| {
        let [probe, policy] = [0, 1].map(|i| spec.is_recorded_as(&ids[i]).unwrap());
        assert_eq!(probe, policy, "{ids:?}");
        probe
    };
    install(&dir, 1.0, false);
    let unrecorded = ids();
    install(&dir, 1.0, true);
    let old = ids();
    assert!(still_valid(&unrecorded), "the weights did not change");

    install(&dir, 2.0, true);
    let new = ids();
    for (i, id) in new.iter().enumerate() {
        assert_ne!(*id, old[i]);
    }
    assert!(!still_valid(&old) && still_valid(&new));

    // A copy without the record of the download is the same model, and other weights are not.
    install(&dir, 2.0, false);
    assert!(!still_valid(&old) && still_valid(&new));
    // Weights that were written after the record are not the ones that it names.
    install(&dir, 2.0, true);
    install_over(&dir, 1.0);
    assert!(still_valid(&old) && !still_valid(&new));
    // The answer cache does not wait for a record: each new file counts as other weights.
    let by_hand = ids();
    install_over(&dir, 3.0);
    assert_eq!(ids()[0], by_hand[0]);
    assert_ne!(ids()[2], by_hand[2]);
}

/// Replace the weights by hand, a minute after the last ones were written.
fn install_over(dir: &Path, value: f32) {
    let weights = dir.join("model.safetensors");
    let written = weights.metadata().unwrap().modified().unwrap();
    let tensor = Tensor::new(&[value], &Device::Cpu).unwrap();
    candle_core::safetensors::save(&HashMap::from([("x", tensor)]), &weights).unwrap();
    let file = std::fs::File::options().append(true).open(&weights);
    let later = written + Duration::from_secs(60);
    file.unwrap().set_modified(later).unwrap();
}

// The name of a built-in checkpoint has no fingerprint, so an update of one was never seen.
#[test]
fn a_policy_and_an_ensemble_name_the_weights_of_a_built_in_checkpoint() {
    let host = Host::new("built_in");
    let home = host.path("shared");
    let env = [("LEMMATA_MODELS_DIR", &*home)];
    let multilingual = home.join("laya/multilingual");
    let data = concat!(env!("CARGO_MANIFEST_DIR"), "/data/customer_support.jsonl");
    install(&home.join("laya"), 1.0, true);
    install(&multilingual, 1.0, true);

    let on = ["-c", "multilingual", "-v", data, "-s", SCHEMA];
    let fit = ["defer", "fit", "--export-policy", "policy.json"];
    let easy = ["--target-accuracy", "0.01", "--confidence", "0.5"];
    host.lemmata(&env, &[&fit[..], &easy, &on].concat())
        .unwrap();
    let members = "english,multilingual";
    let export = ["ensemble", "-c", members, "--export-ensemble", "pool.json"];
    host.lemmata(
        &env,
        &[&export[..], &["--file", data, "-s", SCHEMA]].concat(),
    )
    .unwrap();

    let defer = || {
        let run = ["defer", "run", "--policy", "policy.json", "--file", data];
        let out = host.run(
            &env,
            &[&run[..], &["-c", "multilingual", "-s", SCHEMA]].concat(),
        );
        assert!(out.status.success());
        String::from_utf8(out.stderr).unwrap()
    };
    let classify = ["classify", "--ensemble", "pool.json", "-s", SCHEMA];
    let pool = || host.lemmata(&env, &[&classify[..], &["--text", "Refund me"]].concat());
    let warning = "Its accuracy bound does not carry over";
    assert!(!defer().contains(warning), "{}", defer());
    pool().unwrap();

    // Files of lemmata 0.1.6 name only the repo. They stay valid.
    let new_files = ["policy.json", "pool.json"].map(|name| {
        let path = host.path("work").join(name);
        let text = read(&path);
        let mut old: Value = serde_json::from_str(&text).unwrap();
        for id in ["/checkpoint", "/member_ids/0", "/member_ids/1"] {
            if let Some(id) = old.pointer_mut(id) {
                *id = id.as_str().unwrap().split('@').next().unwrap().into();
            }
        }
        write(&path, &old.to_string());
        (path, text)
    });
    assert!(!defer().contains(warning), "{}", defer());
    pool().unwrap();

    for (path, text) in &new_files {
        write(path, text);
    }
    install(&multilingual, 2.0, true);
    assert!(defer().contains(warning), "{}", defer());
    let error = pool().unwrap_err();
    assert!(error.contains("multilingual changed since"), "{error}");
}

// The directory that was typed had the text of the default, so it was ignored.
#[test]
fn a_download_goes_to_the_directory_that_was_typed_also_when_it_is_models_laya() {
    let host = Host::new("typed");
    let bin = host.path("bin/hf");
    write(&bin, "#!/bin/sh\n");
    std::fs::set_permissions(&bin, PermissionsExt::from_mode(0o755)).unwrap();
    let path = std::env::var("PATH").unwrap();
    let path = PathBuf::from(format!("{}:{path}", host.path("bin").display()));
    let typed = ["-t", "models/laya"];

    for model in ["multilingual", "english"] {
        let by_cli = ["models", "download", model, "--via-hf-cli"];
        let args = [&by_cli[..], &["--dry-run"], &typed].concat();
        let out = host.lemmata(&[("PATH", &path)], &args).unwrap();
        assert!(out.contains("--local-dir models/laya "), "{model}: {out}");
    }
}

// It was downloaded in full, and then no `-c` could use it.
#[test]
fn a_repo_in_the_layout_of_laya_needs_no_config_at_its_root() {
    let host = Host::new("layout");
    laya(
        &host.path("work/models/hf/acme--laya-ft"),
        "encoder.embeddings.weight",
    );
    let out = host.json(
        &[],
        &[
            "classify",
            "-c",
            "hf:acme/laya-ft",
            "--text",
            "Refund me",
            "-s",
            SCHEMA,
            "--format",
            "json",
        ],
    );
    assert!(out[0][1]["answers"]["department"].is_object(), "{out}");
}

// Weights without a config cannot be used, and they hid the complete copy.
#[test]
fn lone_weights_do_not_hide_a_complete_checkpoint() {
    let host = Host::new("lone");
    let complete = host.path("home/.cache/lemmata/models/laya");
    let dir = || {
        let list = host.json(&[], &["models", "list", "--json"]);
        let english = list["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|m| m["model"] == "english")
            .unwrap();
        english["path"].clone()
    };
    write(&host.path("work/models/laya/model.safetensors"), "x");
    assert_eq!(dir(), "models/laya", "no other copy exists");
    laya(&complete, "x");
    assert_eq!(dir(), complete.to_str().unwrap());
}

// A terminal acts on control characters, and the config of a download can hold them.
#[test]
fn a_config_cannot_write_to_the_terminal() {
    let host = Host::new("escape");
    let dir = host.path("m");
    write(
        &dir.join("config.json"),
        r#"{"model_type": "\u001b]0;owned\u0007"}"#,
    );
    let classify = ["classify", "-c", dir.to_str().unwrap(), "-s", SCHEMA];
    let error = host.lemmata(&[], &[&classify[..], &["--text", "Refund me"]].concat());
    let error = error.unwrap_err();
    assert!(error.contains("Unsupported model_type"), "{error}");
    let written: Vec<char> = error.chars().filter(|c| c.is_control()).collect();
    assert!(written.iter().all(|&c| c == '\n'), "{error:?}");

    // `eval` prints the id of a fine-tune, which holds two names of its manifest. One that has
    // control characters is not read.
    let manifest = r#"{"manifest_version": "3", "run_id": "\u001b[2Jx", "status": "completed",
        "base_model": {"repo_id": "\u001b[2Jacme/enc"}}"#;
    write(&dir.join("training_manifest.json"), manifest);
    let spec = ModelSpec {
        family: Checkpoint::English,
        model_dir: Some(dir),
        adapter_dir: None,
        remote: None,
    };
    let id = spec.display_model_id();
    assert!(id.starts_with("local:m@v2:"), "{id:?}");
}
