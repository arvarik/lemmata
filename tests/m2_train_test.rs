//! The self-tests of `train.py` for long runs: live events, checkpoints, small GPUs, devices, and
//! bases that bring Python code.

use std::path::{Path, PathBuf};
use std::process::Command;

const TRAIN_PY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/finetune/templates/train.py"
);

/// Run one self-test of `train.py`. It is skipped when `uv` cannot run the script from its cache:
/// no test downloads PyTorch.
fn self_test(flag: &str, ok: &str) {
    let run = |flag: &str| {
        Command::new("uv")
            .args(["run", "--offline", "--script", TRAIN_PY, flag])
            .output()
    };
    if !run("--help").is_ok_and(|out| out.status.success()) {
        eprintln!("skipped: uv is absent, or has no cached packages for train.py");
        return;
    }
    let out = run(flag).unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    assert!(
        out.status.success() && text(&out.stdout).contains(ok),
        "{}\n{}",
        text(&out.stdout),
        text(&out.stderr)
    );
}

#[test]
fn a_run_survives_a_kill_a_small_gpu_and_nan() {
    self_test("--self-test-recovery", "Recovery self-test OK");
}

#[test]
fn a_label_of_a_taxonomy_counts_by_the_weight_of_its_node() {
    self_test("--self-test-taxonomy", "Taxonomy self-test OK");
}

#[test]
fn no_python_code_from_the_folder_of_a_base_runs() {
    self_test("--self-test-foreign-code", "Foreign-code self-test OK");
}

#[test]
fn training_takes_the_best_device_there_is() {
    self_test("--self-test-device", "Device self-test OK");
}

#[test]
fn l2_batched_loss_streaming_resume_and_fixes_hold() {
    self_test("--self-test-streaming", "Streaming self-test OK");
}

/// A directory with a schema, two splits, and `bin/uv`, a shell script with this body.
#[cfg(unix)]
fn workspace(name: &str, uv_body: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let dir = std::env::temp_dir().join(format!("lemmata_m2_{name}_{}", std::process::id()));
    std::fs::create_dir_all(dir.join("bin")).unwrap();
    let uv = dir.join("bin/uv");
    std::fs::write(&uv, format!("#!/bin/sh\n{uv_body}")).unwrap();
    std::fs::set_permissions(&uv, std::fs::Permissions::from_mode(0o755)).unwrap();
    let schema = r#"{"team": {"type": "choice", "instructions": "Team", "criteria": ["a", "b"]}}"#;
    std::fs::write(dir.join("schema.json"), schema).unwrap();
    for (split, text) in [("train", "Refund me"), ("val", "It crashes")] {
        let row = format!(r#"{{"state": "{text}", "ground_truth": {{"team": "a"}}}}"#);
        std::fs::write(dir.join(split).with_extension("jsonl"), row).unwrap();
    }
    dir
}

/// What `lemmata finetune <action> --out <out> <flags>` prints in that directory.
#[cfg(unix)]
fn finetune(dir: &Path, action: &str, out: &str, flags: &str) -> String {
    let path = std::env::var("PATH").unwrap();
    let data = "-c eurobert --train train.jsonl --val val.jsonl --schema schema.json --out";
    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .current_dir(dir)
        .env("PATH", format!("{}:{path}", dir.join("bin").display()))
        .env("LEMMATA_DEVICE", "cpu") // for inference here, and not for the training
        .env("LEMMATA_MODELS_DIR", dir.join("models"))
        .env("LEMMATA_CACHE_DIR", dir.join("cache"))
        .args(["finetune", action])
        .args(data.split(' ').chain([out]).chain(flags.split(' ')))
        .output()
        .unwrap();
    String::from_utf8(out.stdout).unwrap() + &String::from_utf8(out.stderr).unwrap()
}

/// The flags for train.py reach the bundle's command (`finetune prepare`) and the training that
/// `finetune run` starts, here with a `uv` that only writes down its arguments.
#[cfg(unix)]
#[test]
fn the_flags_of_train_py_reach_the_bundles_command_and_the_run() {
    let dir = workspace(
        "flags",
        "for a; do echo \"$a\"; done > \"$0.args\"\nexit 1\n",
    );
    let read = |file: &str| std::fs::read_to_string(dir.join(file)).unwrap();
    let finetune = |action: &str, flags: &str| finetune(&dir, action, action, flags);
    // The arguments of the last run, without the script: see the next test.
    let args = || {
        let args = read("bin/uv.args").replace('\n', " ");
        let (uv, train) = args
            .split_once("/train.py --bundle-dir run/bundle ")
            .expect(&args);
        let uv = uv.rsplit_once(' ').expect(&args).0;
        format!("{uv} | {train}")
    };
    let flags = "--device mps --save-every-mins 2.5 --metrics-out m.json --tensorboard logs \
                 --wandb team/run;1";
    let given = "--device mps --save-every-mins 2.5 --metrics-out m.json --tensorboard logs \
                 --wandb 'team/run;1' --no-save-every-eval";
    let asked = format!("{flags} --save-every-eval false --lr-head 0.003");
    let uv_run = "uv run --with wandb --with tensorboard";

    let said = finetune("prepare", &asked);
    let unwrapped = said.replace(" \\\n    ", " ");
    let here = "LEMMATA_STARTED_IN=\"$OLDPWD\"";
    let next = format!("(cd prepare/bundle && {here} {uv_run} train.py {given})");
    assert!(unwrapped.contains(&next), "{said}");
    let run_md = read("prepare/bundle/RUN.md");
    for command in [
        format!("bundle && {uv_run} train.py {given}\n"),
        format!("{uv_run} train.py {given} --resume\n"),
    ] {
        assert!(run_md.contains(&command), "{command}\n{run_md}");
    }

    // Events of an earlier run in the directory are not the new run's.
    std::fs::create_dir_all(dir.join("run/artifacts")).unwrap();
    std::fs::write(dir.join("run/artifacts/events.jsonl"), "{}\n").unwrap();
    let said = finetune("run", &format!("{asked} --patience 4"));
    let want =
        format!("run --with wandb --with tensorboard | --patience 4 {flags} --no-save-every-eval ");
    assert!(args().starts_with(&want), "{}\n{said}", args());
    assert!(said.contains("! No download record"), "{said}");
    assert!(!dir.join("run/artifacts/events.jsonl").exists());
    for bundle in ["prepare", "run"] {
        let manifest = read(&format!("{bundle}/bundle/bundle_manifest.json"));
        let manifest: serde_json::Value = serde_json::from_str(&manifest).unwrap();
        assert_eq!(manifest["hyperparameters"]["lr_head"], 0.003);
    }

    // Without them, train.py's own defaults hold. --cpu wins over --device.
    finetune("run", "--cpu --device cuda");
    let args = args();
    let args = args.split(" --local-base-dir").next().unwrap().trim_end();
    assert_eq!(args, "run | --cpu");
    std::fs::remove_dir_all(dir).unwrap();
}

/// `finetune run` and `prepare` change nothing in a directory where a train.py still trains, and the
/// train.py of the run finds the lock free.
#[cfg(unix)]
#[test]
fn a_run_leaves_the_directory_of_a_running_training_alone() {
    // As `only_trainer` in train.py takes it, in the folder of the user.
    let dir = workspace(
        "in_use",
        "cd \"$LEMMATA_STARTED_IN\" && python3 -c 'import fcntl, os; \
         fcntl.flock(os.open(\"run/artifacts\", 0), fcntl.LOCK_EX | fcntl.LOCK_NB)' \
         && touch \"$0.locked\"\nexit 1\n",
    );
    let artifacts = dir.join("run/artifacts");
    let (events, uv) = (artifacts.join("events.jsonl"), dir.join("bin/uv.locked"));
    std::fs::create_dir_all(&artifacts).unwrap();
    std::fs::write(&events, "{}\n").unwrap();
    let lock = std::fs::File::open(&artifacts).unwrap();
    lock.try_lock().unwrap();
    for (action, flags) in [
        ("run", "--cpu"),
        ("run", "--cpu --resume"),
        ("prepare", "--epochs 1"),
    ] {
        let said = finetune(&dir, action, "run", flags);
        assert!(said.contains("Another training still writes"), "{said}");
        assert!(
            events.exists() && !dir.join("run/bundle").exists(),
            "{said}"
        );
    }
    lock.unlock().unwrap();
    let said = finetune(&dir, "run", "run", "--cpu");
    assert!(uv.exists() && !events.exists(), "{said}");
    std::fs::remove_dir_all(dir).unwrap();
}

/// `uv` makes one environment per script path, and Python compiles all of PyTorch in each new one.
/// So every run with the same train.py starts the same copy of it. This `uv` lets the real train.py
/// check the bundle, when it was started beside the files that keep out the ones of other folders.
#[cfg(unix)]
#[test]
fn every_run_with_the_same_train_py_starts_the_same_copy() {
    let uv = "[ -f .venv/pyvenv.cfg ] && [ -f \"${2##*/}\" ] || exit 9
              echo \"$2\" >> \"$0.scripts\"; shift; exec python3 \"$@\" --dry-validate\n";
    let dir = workspace("shared", uv);
    let read = |file: &Path| std::fs::read_to_string(dir.join(file)).unwrap();
    // The script that the last run started.
    let start = |out: &str, flags: &str| {
        let said = finetune(&dir, "run", out, flags);
        // It found the bundle by a relative path, and it wrote next to the bundle.
        let written = dir.join(out).join("artifacts/dry_run_inputs.sha256.bin");
        std::fs::remove_file(written).expect(&said);
        let script = PathBuf::from(read("bin/uv.scripts".as_ref()).lines().last().unwrap());
        let bundled = Path::new(out).join("bundle/train.py");
        assert!(read(&script) == read(&bundled), "{}", script.display());
        script
    };
    let shared = start("a", "--cpu");
    assert!(shared.starts_with(dir.join("cache/trainers")), "{shared:?}");
    assert_eq!(start("b", "--cpu"), shared);
    // Another train.py: its header names other PyTorch wheels.
    assert_ne!(
        start("c", "--cpu --cuda cpu"),
        start("a", "--cpu --cuda cu129")
    );

    // Something else in its place is replaced. The file behind a link stays as it is.
    std::fs::write(&shared, "exit('old')").unwrap();
    let config = shared.with_file_name("uv.toml");
    std::fs::write(&config, "offline = false").unwrap();
    assert_eq!(start("a", "--cpu"), shared);
    assert_eq!(read(&config), "");
    std::fs::write(dir.join("mine.py"), "exit('mine')").unwrap();
    std::fs::remove_file(&shared).unwrap();
    std::os::unix::fs::symlink(dir.join("mine.py"), &shared).unwrap();
    assert_eq!(start("a", "--cpu"), shared);
    assert_eq!(read("mine.py".as_ref()), "exit('mine')");

    // Several first runs at once.
    std::fs::remove_dir_all(dir.join("cache")).unwrap();
    std::fs::remove_file(dir.join("bin/uv.scripts")).unwrap();
    std::thread::scope(|s| {
        for out in ["d", "e", "f", "g"] {
            s.spawn(move || start(out, "--cpu"));
        }
    });
    let started = read("bin/uv.scripts".as_ref());
    assert!(started.lines().all(|l| Path::new(l) == shared), "{started}");
    let left = std::fs::read_dir(shared.parent().unwrap()).unwrap();
    let mut left: Vec<_> = left.map(|entry| entry.unwrap().file_name()).collect();
    left.sort();
    // `uv` takes the nearest of the empty ones, so no folder above the script has a say.
    let guards = [".python-version", ".venv", "pyproject.toml"];
    assert_eq!(left, [&guards[..], &["train.py", "uv.toml"]].concat());

    // Without a cache to write to, the bundle's own file trains.
    std::fs::remove_dir_all(dir.join("cache")).unwrap();
    std::fs::write(dir.join("cache"), "").unwrap();
    assert!(start("a", "--cpu").ends_with("a/bundle/train.py"));
    std::fs::remove_dir_all(dir).unwrap();
}

/// `gpu setup` prepares the environment of the runs that come later, so it starts the same copy.
/// This `uv` only writes down its arguments. Under the name `nvidia-smi` it reports a GPU.
#[cfg(unix)]
#[test]
fn gpu_setup_and_a_later_run_start_the_same_copy() {
    use std::os::unix::fs::symlink;
    let uv = "[ \"$1\" != run ] || [ -f .venv/pyvenv.cfg ] || exit 9
              echo \"$*\" >> \"$0.args\"\necho 0, NVIDIA L4, 23034, 570.133.20, 8.9\n";
    let dir = workspace("setup", uv);
    symlink("uv", dir.join("bin/nvidia-smi")).unwrap();
    symlink(env!("CARGO_BIN_EXE_lemmata"), dir.join("bin/lemmata")).unwrap();
    let commands = format!(
        "lemmata gpu setup --nvme-dir {}
         . ./.env.lemmata
         lemmata finetune run -c eurobert --train train.jsonl --val val.jsonl \\
           --schema schema.json --out run",
        dir.display()
    );
    let path = std::env::var("PATH").unwrap();
    let said = Command::new("sh")
        .current_dir(&dir)
        .env("PATH", format!("{}:{path}", dir.join("bin").display()))
        .env("LEMMATA_MODELS_DIR", dir.join("models"))
        .env_remove("CUDA_VISIBLE_DEVICES")
        .env_remove("LEMMATA_DEVICE")
        .args(["-c", &commands])
        .output()
        .unwrap();
    let args = std::fs::read_to_string(dir.join("bin/uv.args")).unwrap();
    let started: Vec<&str> = args
        .split_whitespace()
        .filter(|a| a.ends_with("/train.py"))
        .collect();
    assert!(
        started.len() == 2 && started[0] == started[1],
        "{args}\n{said:?}"
    );
    std::fs::remove_dir_all(dir).unwrap();
}
