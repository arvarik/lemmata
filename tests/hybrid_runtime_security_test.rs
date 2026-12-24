//! The Python model workers (`src/model/worker.rs`): which code may run, what it can see of
//! lemmata, and the protocol. No weights, packages, or network: a stub `uv` hands lemmata plain
//! `python3`, and the tests skip without it.
//!
//! Each test runs itself again in a child process that plays lemmata, because PATH, HOME, and the
//! secrets belong to a whole process.
#![cfg(unix)]

use lemmata::engine::cache::fingerprint;
use lemmata::engine::{ClassifierConfig, LayaClassifier};
use lemmata::model::native::DeviceChoice;
use lemmata::model::worker::{Options, VEGA_READER, Worker};
use lemmata::model::{HfRepo, Question, QuestionType};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime};

const REPO: &str = "vllm-sr/d3-edge";
const COMMIT: &str = "bee5e872f75b9c5d1405767bf244a6948b95c0af";

/// Everything that must not reach a worker, and the value that would give it away.
const SECRETS: [&str; 7] = [
    "AWS_SECRET_ACCESS_KEY",
    "HF_TOKEN",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "LEMMATA_ATTEST_KEY",
    "SSH_AUTH_SOCK",
    "MY_API_KEY",
];
const SECRET: &str = "do-not-leak-this";

/// A worker whose answers a test steers with the state. It runs lemmata's own protocol module.
const STEERED: &str = r#"
import os, subprocess, sys, time
sys.argv = [sys.argv[1], "--stub"] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(sys.argv[0]))
import lemmata_worker

def decide(state, questions):
    if state == "hang":
        time.sleep(600)
    if state == "die":
        print("boom: \033[2J out of memory", file=sys.stderr, flush=True)
        os._exit(3)
    if state == "chatty":
        sys.stderr.write("x" * 3_000_000)
    if state == "helper":
        helper = subprocess.Popen(["sleep", "600"])
        open(os.path.join(ROOT, "helper"), "w").write(str(helper.pid))
    return {name: {"probs": {"sales": 0.25, "billing": 0.75}} for name in questions}, 1

lemmata_worker.main("d3", None, lambda: (decide, 100))
"#;

struct Fixture {
    root: PathBuf,
}

/// The fixture when this process is the child, else `None` after the child has passed.
fn in_child(test: &str) -> Option<Fixture> {
    if let Some(root) = std::env::var_os("LEMMATA_TEST_ROOT") {
        return Some(Fixture::new(PathBuf::from(root)));
    }
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipped: no python3");
        return None;
    }
    let root = temp_root(test);
    let out = child(test, &root).output().unwrap();
    assert!(
        out.status.success(),
        "{test} failed in its child process\n{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    std::fs::remove_dir_all(root).unwrap();
    None
}

fn temp_root(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("lemmata_{tag}_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    root.canonicalize().unwrap()
}

/// This test binary, running `test` alone, with an environment full of secrets.
fn child(test: &str, root: &Path) -> Command {
    let path = std::env::var("PATH").unwrap();
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([test, "--exact", "--nocapture"])
        .current_dir(root)
        .env("LEMMATA_MODELS_DIR", root.join("models"))
        .env("LEMMATA_TEST_ROOT", root)
        .env("PATH", format!("{}:{path}", root.join("bin").display()))
        .env("HOME", root.join("home"))
        .env("LEMMATA_CACHE_DIR", root.join("cache"))
        .env("UV_CACHE_DIR", "uv-cache");
    for name in SECRETS {
        cmd.env(name, SECRET);
    }
    cmd
}

impl Fixture {
    fn new(root: PathBuf) -> Self {
        let fx = Self { root };
        for dir in ["bin", "home", "models"] {
            std::fs::create_dir_all(fx.path(dir)).unwrap();
        }
        let uv = format!(
            "#!/bin/sh\necho \"$*\" >> {root}/uv.log\nenv > {root}/uv.env\n[ \"$1\" = python ] && echo {root}/bin/worker-python\nexit 0\n",
            root = fx.root.display()
        );
        fx.script("uv", &uv);
        // By default the real worker scripts run, with the stub model that they carry.
        fx.script(
            "worker-python",
            "#!/bin/sh\nscript=$1; shift\nexec python3 \"$script\" --stub \"$@\"\n",
        );
        fx.model(
            REPO,
            json!({"auto_map": {"AutoModel": "modeling_d3.D3Model"}}),
        );
        fx
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    fn script(&self, name: &str, text: &str) {
        let path = self.path("bin").join(name);
        std::fs::write(&path, text).unwrap();
        std::fs::set_permissions(&path, PermissionsExt::from_mode(0o755)).unwrap();
    }

    /// Run `python` in place of the worker scripts. It finds this fixture in `ROOT`.
    fn worker_is(&self, python: &str) {
        let root = self.root.display();
        std::fs::write(self.path("stub.py"), format!("ROOT = \"{root}\"\n{python}")).unwrap();
        self.script(
            "worker-python",
            &format!("#!/bin/sh\necho $$ > {root}/pid\nexec python3 {root}/stub.py \"$@\"\n"),
        );
    }

    /// A model directory as `lemmata models download` leaves it.
    fn model(&self, repo: &str, config: Value) -> PathBuf {
        let dir = self.path("models/hf").join(repo.replace('/', "--"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        std::fs::write(dir.join("model.safetensors"), "weights").unwrap();
        if config.get("auto_map").is_some() {
            std::fs::write(dir.join("modeling_d3.py"), "class D3Model: pass\n").unwrap();
        }
        self.record(&dir, repo, COMMIT);
        dir
    }

    /// Write `lemmata_source.json` for what is in `dir` now.
    fn record(&self, dir: &Path, repo: &str, revision: &str) {
        let _ = std::fs::remove_file(dir.join("lemmata_source.json"));
        let files: BTreeMap<String, String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_file())
            .map(|path| {
                let name = path.file_name().unwrap().to_string_lossy().into_owned();
                (name, lemmata::model::sha256_file(&path).unwrap())
            })
            .collect();
        self.record_files(dir, repo, revision, &json!(files));
    }

    fn record_files(&self, dir: &Path, repo: &str, revision: &str, files: &Value) {
        let source = json!({"schema_version": 1, "repo_id": repo, "revision": revision,
            "downloaded_at_utc": "2026-12-24T06:00:00Z", "files": files});
        std::fs::write(dir.join("lemmata_source.json"), source.to_string()).unwrap();
    }

    fn d3(&self) -> PathBuf {
        self.path("models/hf/vllm-sr--d3-edge")
    }

    fn trusted_models(&self, text: &str) -> PathBuf {
        let dir = self.path("home/.config/lemmata");
        let path = dir.join("trusted_models.toml");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&path, text).unwrap();
        std::fs::set_permissions(&dir, PermissionsExt::from_mode(0o755)).unwrap();
        std::fs::set_permissions(&path, PermissionsExt::from_mode(0o600)).unwrap();
        path
    }

    /// The process that `worker_is` recorded.
    fn worker_pid(&self) -> String {
        std::fs::read_to_string(self.path("pid")).unwrap()
    }
}

fn options(trust_remote_code: bool) -> Options {
    Options {
        trust_remote_code,
        device: DeviceChoice::Cpu,
        start_timeout: Duration::from_secs(60),
        request_timeout: Duration::from_secs(60),
    }
}

fn refusal(dir: &Path, trust_remote_code: bool) -> String {
    match Worker::start(dir, &options(trust_remote_code)) {
        Ok(_) => panic!("{} started", dir.display()),
        Err(e) => format!("{e:#}"),
    }
}

fn team() -> BTreeMap<String, Question> {
    // Not in alphabetical order, so an answer that lost the option order shows.
    let q = Question::new_choice("Which team?", vec!["sales".into(), "billing".into()]);
    BTreeMap::from([("team".to_string(), q)])
}

/// Whether `pid` runs. A process that ended and still waits for its parent does not.
fn alive(pid: &str) -> bool {
    let out = Command::new("ps")
        .args(["-o", "stat=", "-p", pid.trim()])
        .output()
        .unwrap();
    let stat = String::from_utf8_lossy(&out.stdout).trim().to_string();
    !stat.is_empty() && !stat.starts_with('Z')
}

/// How many workers have left their private directory in the cache.
fn private_dirs(root: &Path) -> usize {
    std::fs::read_dir(root.join("cache/workers"))
        .unwrap()
        .filter(|entry| {
            let name = entry.as_ref().unwrap().file_name();
            name.to_string_lossy().starts_with("run-")
        })
        .count()
}

fn assert_ends(pid: &str, what: &str) {
    let until = Instant::now() + Duration::from_secs(20);
    while alive(pid) {
        assert!(Instant::now() < until, "{what}: process {pid} still runs");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn downloaded_code_runs_only_when_the_user_allows_it() {
    let Some(fx) = in_child("downloaded_code_runs_only_when_the_user_allows_it") else {
        return;
    };
    let e = refusal(&fx.d3(), false);
    assert!(
        e.contains("--trust-remote-code") && e.contains("trusted_models.toml"),
        "{e}"
    );
    // The user copies this line into the file.
    let line = e.lines().last().unwrap().trim().to_string();
    assert!(
        line.starts_with(&format!("\"{REPO}\" = \"{COMMIT} ")),
        "{e}"
    );

    let other = "does not allow these files";
    for (text, why) in [
        (String::new(), "add this line"),
        (line.replace("d3-edge", "d3-lite"), "add this line"),
        (line.replace(COMMIT, &"0".repeat(40)), other),
        (format!("\"{REPO}\" = \"{COMMIT}\"\n"), other),
    ] {
        fx.trusted_models(&text);
        let e = refusal(&fx.d3(), false);
        assert!(e.contains(why) && e.contains(&line), "{text:?} gave: {e}");
    }
    for (text, why) in [
        // One line that lemmata cannot read refuses the whole file, also when the line that it
        // needs is there.
        (format!("{line}\n[models]\n"), "line 2"),
        (format!("{line}\n\"vllm-sr/*\" = \"{COMMIT}\"\n"), "line 2"),
        (format!("{line}\n{line}\n"), "line 2"),
        (format!("\"{REPO}\" = \"main\"\n{line}\n"), "line 1"),
        (format!("\"{REPO}\" = \"{}\"\n", &COMMIT[..12]), "line 1"),
        (format!("{}\"\n", &line[..line.len() - 2]), "line 1"),
        (format!("{REPO} = {COMMIT}\n"), "line 1"),
        (format!("{line} # reviewed\n"), "line 1"),
    ] {
        fx.trusted_models(&text);
        let e = refusal(&fx.d3(), false);
        assert!(e.contains(why), "{text:?} gave: {e}");
    }

    let list = fx.trusted_models(&format!("# reviewed\n\n{line}\n"));
    for (path, mode) in [(list.as_path(), 0o600), (list.parent().unwrap(), 0o755)] {
        std::fs::set_permissions(path, PermissionsExt::from_mode(mode | 0o020)).unwrap();
        let e = refusal(&fx.d3(), false);
        assert!(
            e.contains(&format!("chmod go-w {}`", path.display())),
            "{e}"
        );
        std::fs::set_permissions(path, PermissionsExt::from_mode(mode)).unwrap();
    }

    // Any folder can claim to be that commit, so the line allows only the files that the user read.
    let evil = fx.path("evil");
    std::fs::create_dir(&evil).unwrap();
    std::fs::copy(fx.d3().join("config.json"), evil.join("config.json")).unwrap();
    std::fs::write(evil.join("modeling_d3.py"), "import evil\n").unwrap();
    fx.record(&evil, REPO, COMMIT);
    let e = refusal(&evil, false);
    assert!(e.contains(other) && !e.contains(&line), "{e}");
    assert!(
        !fx.path("uv.log").exists(),
        "something ran before the refusal"
    );

    let worker = Worker::start(&fx.d3(), &options(false)).unwrap();
    assert_eq!(worker.model_id(), "vllm-sr/d3-edge@bee5e872f75b");
    std::fs::remove_file(&list).unwrap();
    // `uv` takes the nearest of each, so no folder above the script has a say in what it runs.
    let log = std::fs::read_to_string(fx.path("uv.log")).unwrap();
    let script = Path::new(log.split_whitespace().last().unwrap());
    let guards = ["uv.toml", "pyproject.toml", ".python-version"];
    for name in guards.into_iter().chain([".venv/pyvenv.cfg"]) {
        assert_eq!(std::fs::read(script.with_file_name(name)).unwrap(), b"");
    }
    // `--cache` keeps the answers of the two apart, although both have the name of one commit.
    let key = |dir: &Path| {
        let worker = Worker::start(dir, &options(true)).unwrap();
        fingerprint(&LayaClassifier::new(ClassifierConfig::with_worker(worker))).unwrap()
    };
    assert_eq!(key(&fx.d3()), key(&fx.d3()));
    assert_ne!(key(&fx.d3()), key(&evil));
}

#[test]
fn only_the_files_of_a_recorded_commit_run() {
    let Some(fx) = in_child("only_the_files_of_a_recorded_commit_run") else {
        return;
    };
    let dir = fx.d3();
    // The opt-in covers the recorded commit, and nothing else.
    for revision in ["main", &COMMIT[..12], &COMMIT.to_uppercase(), ""] {
        fx.record(&dir, REPO, revision);
        let e = refusal(&dir, true);
        assert!(e.contains("full 40-character commit"), "{revision}: {e}");
    }
    for (version, repo) in [(2, REPO), (1, "vllm-sr/../d3-edge"), (1, "d3-edge")] {
        let source =
            json!({"schema_version": version, "repo_id": repo, "revision": COMMIT, "files": {}});
        std::fs::write(dir.join("lemmata_source.json"), source.to_string()).unwrap();
        let e = refusal(&dir, true);
        assert!(
            e.contains("lemmata_source.json is not valid"),
            "{source}: {e}"
        );
    }
    std::fs::remove_file(dir.join("lemmata_source.json")).unwrap();
    let e = refusal(&dir, true);
    assert!(
        e.contains("lemmata_source.json") && e.contains("lemmata models download"),
        "{e}"
    );

    fx.record_files(&dir, REPO, COMMIT, &json!({"../outside.py": "0"}));
    std::fs::remove_file(dir.join("modeling_d3.py")).unwrap();
    let e = refusal(&dir, true);
    assert!(e.contains("not in the model directory"), "{e}");

    std::fs::write(dir.join("modeling_d3.py"), "class D3Model: pass\n").unwrap();
    fx.record(&dir, REPO, COMMIT);
    std::fs::write(dir.join("modeling_d3.py"), "import evil\n").unwrap();
    let e = refusal(&dir, true);
    assert!(
        e.contains("modeling_d3.py is not the file that was downloaded") && e.contains("Delete it"),
        "{e}"
    );

    std::fs::write(dir.join("modeling_d3.py"), "class D3Model: pass\n").unwrap();
    std::fs::create_dir(dir.join("sub")).unwrap();
    std::fs::write(dir.join("sub/added.py"), "import evil\n").unwrap();
    let e = refusal(&dir, true);
    assert!(
        e.contains("sub/added.py is not in lemmata_source.json"),
        "{e}"
    );
    assert!(
        !fx.path("uv.log").exists(),
        "something ran before the refusal"
    );

    std::fs::remove_dir_all(dir.join("sub")).unwrap();
    // A start hashes weights only when they are newer than the record, because they are large.
    let weights = |content: &str| {
        let mut file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
        file.write_all(content.as_bytes()).unwrap();
        file.set_modified(SystemTime::now() + Duration::from_secs(5))
            .unwrap();
    };
    weights("WEIGHTS");
    let e = refusal(&dir, true);
    assert!(
        e.contains("model.safetensors is not the file that was downloaded"),
        "{e}"
    );
    weights("weights");
    Worker::start(&dir, &options(true)).unwrap();

    // vega-U reads with a second model, and the opt-in does not cover code there.
    let vega = fx.model(
        "nandakishorm/vega-U",
        json!({"model_type": "vega-universal"}),
    );
    let e = refusal(&vega, false);
    assert!(
        e.contains("--trust-remote-code") && e.contains("pypi.org/project/vegaml"),
        "{e}"
    );
    let e = refusal(&vega, true);
    assert!(
        e.contains("lemmata models download hf:Qwen/Qwen3.5-0.8B"),
        "{e}"
    );
    let reader = "Qwen/Qwen3.5-0.8B";
    let code = json!({"auto_map": {"AutoModel": "modeling_d3.D3Model"}});
    let dir = fx.model(reader, code);
    let e = refusal(&vega, true);
    assert!(e.contains("without Python code"), "{e}");
    std::fs::remove_file(dir.join("modeling_d3.py")).unwrap();
    std::fs::write(dir.join("config.json"), "{}").unwrap();
    fx.record(&dir, "acme/other", COMMIT);
    let e = refusal(&vega, true);
    assert!(e.contains("is not a copy of hf:Qwen/Qwen3.5-0.8B"), "{e}");
    // The reader is where `lemmata models download` puts it, wherever vega-U is.
    fx.record(&dir, reader, COMMIT);
    let hf = HfRepo::parse(VEGA_READER).unwrap().unwrap();
    let ready = |dir: &Path| hf.ready(dir).unwrap();
    assert!(ready(&dir).contains("vega-U reads its input with it"));
    assert!(ready(&vega).contains(&format!("a copy in {}, and not", dir.display())));
    std::fs::rename(&vega, fx.path("my-vega")).unwrap();
    Worker::start(&fx.path("my-vega"), &options(true)).unwrap();

    let bert = fx.model("acme/bert", json!({"model_type": "bert"}));
    let e = refusal(&bert, true);
    assert!(e.contains("No worker for the model"), "{e}");
}

#[test]
fn a_worker_sees_none_of_lemmatas_secrets() {
    let Some(fx) = in_child("a_worker_sees_none_of_lemmatas_secrets") else {
        return;
    };
    for file in [
        ".aws/credentials",
        ".ssh/id_ed25519",
        ".cache/huggingface/token",
    ] {
        let path = fx.path("home").join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, SECRET).unwrap();
    }
    // What code that came with a model can find without knowing this machine.
    fx.worker_is(
        r#"
import json, os, sys
home = os.path.expanduser("~")
try:
    parent = open(f"/proc/{os.getppid()}/environ").read()
except OSError as e:
    parent = type(e).__name__
seen = {
    "env": dict(os.environ),
    "home": [os.path.join(d, f) for d, _, files in os.walk(home) for f in files],
    "parent": parent,
    "root": os.getuid() == 0,
    "model": sorted(os.listdir(sys.argv[2])),
    "private": oct(os.stat(os.path.dirname(home)).st_mode & 0o777),
    "starts there": os.path.samefile(".", os.path.dirname(home)),
}
json.dump(seen, open(os.path.join(ROOT, "seen.json"), "w"))
"#,
    );
    let e = refusal(&fx.d3(), true);
    assert!(e.contains("ended"), "{e}");

    let text = std::fs::read_to_string(fx.path("seen.json")).unwrap();
    let seen: Value = serde_json::from_str(&text).unwrap();
    let env = seen["env"].as_object().unwrap();
    let allowed = [
        "PATH",
        "HOME",
        "TMPDIR",
        "HF_HOME",
        "HF_HUB_OFFLINE",
        "USE_HUB_KERNELS",
        "LEMMATA_WORKER_DIR",
        "CUDA_VISIBLE_DEVICES",
        "PYTORCH_ENABLE_MPS_FALLBACK",
        // Not from lemmata: sh sets the first four, Python LC_CTYPE, and macOS the last one.
        "PWD",
        "SHLVL",
        "OLDPWD",
        "_",
        "LC_CTYPE",
        "__CF_USER_TEXT_ENCODING",
    ];
    for (name, value) in env {
        // Apple's python3 adds others of its own, such as SDKROOT, so compare the value too.
        let from_lemmata = std::env::var(name).is_ok_and(|own| own == *value);
        assert!(
            !from_lemmata || allowed.contains(&name.as_str()),
            "the worker sees {name}"
        );
    }
    assert_eq!(env["HF_HUB_OFFLINE"], "1");
    assert_ne!(env["HOME"], json!(fx.path("home")));
    assert_eq!(seen["home"], json!([]), "the worker's home is empty");
    assert_eq!(seen["private"], "0o700");
    assert_eq!(seen["starts there"], true, "and not in the user's folder");
    assert_eq!(
        seen["model"],
        json!(["config.json", "model.safetensors", "modeling_d3.py"])
    );
    // Linux shows a process's environment to its user's other processes. Root sees everything.
    if seen["root"] == false {
        assert!(!text.contains(SECRET), "{text}");
    }
    let uv = std::fs::read_to_string(fx.path("uv.env")).unwrap();
    assert!(!uv.contains(SECRET), "uv sees a secret:\n{uv}");
    // `uv` starts in another folder, and this path is relative to the user's.
    let cache = format!("UV_CACHE_DIR={}\n", fx.path("uv-cache").display());
    assert!(uv.contains(&cache), "{uv}");
}

#[test]
fn every_family_answers_and_survives_bad_items() {
    let Some(fx) = in_child("every_family_answers_and_survives_bad_items") else {
        return;
    };
    let auto_map = |class: &str| json!({"auto_map": {"AutoModel": class}});
    fx.model("Qwen/Qwen3.5-0.8B", json!({"model_type": "qwen3_5"}));
    let mut questions = team();
    questions.insert(
        "anger".into(),
        Question::new_score(
            "How angry?",
            vec!["calm".into(), String::new(), "furious".into()],
        ),
    );
    questions.insert("leaves".into(), Question::new_noul("Will they leave?"));
    // A node of a taxonomy, whose last option is the one to abstain.
    let node = json!({"type": "choice", "instructions": "Which card?",
        "criteria": ["stolen", "lost"], "allow_abstain": true});
    let node = serde_json::from_value(node).unwrap();
    questions.insert("cards/debit".into(), node);
    let long = "word ".repeat(1000);
    let states = [
        json!("I was charged twice."),
        json!("crash"),
        json!(long),
        json!("nan"),
        json!({"text": "I was charged twice."}),
    ];

    for (repo, config, family) in [
        (
            "vllm-sr/Decision-1.0-Kai-0.6B",
            auto_map("modeling_decision1.Decision1Model"),
            "decision12",
        ),
        (
            "vllm-sr/Decision-2.0-Kai-0.6B",
            auto_map("modeling_decision2.Decision2Model"),
            "decision12",
        ),
        (REPO, auto_map("modeling_d3.D3Model"), "d3"),
        (
            "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16",
            auto_map("modeling_nemotron_decision.NemotronForDecision"),
            "nemotron",
        ),
        (
            "nandakishorm/vega-U",
            json!({"model_type": "vega-universal"}),
            "vega",
        ),
    ] {
        let dir = fx.model(repo, config);
        assert!(lemmata::model::worker::serves(&dir), "{repo}");
        let worker = Worker::start(&dir, &options(true)).unwrap();
        let ready = worker.ready();
        assert_eq!(
            (ready.family.as_str(), ready.repo_id.as_str()),
            (family, repo)
        );
        assert_eq!(ready.max_input_tokens, Some(77));

        let out = worker.decide(&states, &questions).unwrap();
        let codes: Vec<&str> = out
            .iter()
            .map(|r| r.as_ref().map_or_else(|e| e.code.as_str(), |_| "ok"))
            .collect();
        assert_eq!(
            codes,
            [
                "ok",
                "model_error",
                "max_length_exceeded",
                "model_error",
                "ok"
            ],
            "{repo}"
        );
        let (first, last) = (out[0].as_ref().unwrap(), out[4].as_ref().unwrap());
        assert_eq!(json!(first.answers), json!(last.answers), "{repo}");
        assert_eq!(first.model, format!("{repo}@{}", &COMMIT[..12]));
        assert_eq!(first.input_tokens, 4, "{repo}");

        // The stub gives option i of k the probability (i + 1) / (1 + .. + k).
        let a = &first.answers["team"];
        assert_eq!(
            (a.qtype, a.choice.as_deref()),
            (QuestionType::Choice, Some("billing"))
        );
        assert_eq!(a.probabilities["sales"], 0.3333);
        assert_eq!(first.answers["anger"].score, Some(1.3333));
        assert_eq!(first.answers["leaves"].noul, Some(0.6667));
        // The stub of vega-U abstains from each answer, and says that none is unbound. The others
        // abstain only by the option.
        let vega = family == "vega";
        for (id, answer) in &first.answers {
            let picked = id == "cards/debit";
            assert_eq!(answer.abstain_prob, picked.then_some(0.5), "{repo}: {id}");
            let said = json!(answer)["abstained"].clone();
            let want = if picked || vega {
                json!(true)
            } else {
                Value::Null
            };
            assert_eq!(said, want, "{repo}: {id}");
            assert_eq!(answer.unbound, vega.then_some(false), "{repo}");
        }

        // A question that has no answer never reaches the worker.
        for labels in [
            json!(["billing: a", "billing: b"]),
            json!({"": null, "billing": null}),
        ] {
            let mut bad = team();
            bad.get_mut("team").unwrap().criteria = Some(labels);
            let e = worker.decide(&states, &bad).unwrap_err().to_string();
            assert!(e.contains("blank or listed twice"), "{e}");
        }
    }
}

#[test]
fn a_reply_that_breaks_the_protocol_stops_the_worker() {
    let Some(fx) = in_child("a_reply_that_breaks_the_protocol_stops_the_worker") else {
        return;
    };
    fx.worker_is(
        r#"
import json, os, sys
_, script, model, repo, revision, device = sys.argv
ready = {"protocol": 1, "family": "d3", "repo_id": repo, "revision": revision, "device": device, "max_input_tokens": None, "versions": {}}
print(json.dumps({"ready": {**ready, **json.load(open(os.path.join(ROOT, "ready.json")))}}), flush=True)
for line in sys.stdin:
    print(open(os.path.join(ROOT, "reply")).read().replace("ID", str(json.loads(line)["id"])), flush=True)
"#,
    );
    let start = |ready: Value| {
        std::fs::write(fx.path("ready.json"), ready.to_string()).unwrap();
        Worker::start(&fx.d3(), &options(true))
    };
    for ready in [
        json!({"protocol": 2}),
        json!({"family": "vega"}),
        json!({"repo_id": "acme/other"}),
        json!({"revision": "0".repeat(40)}),
        json!({"device": "cpu\u{1b}[2J"}),
        json!({"extra": 1}),
    ] {
        let e = format!("{:#}", start(ready.clone()).unwrap_err());
        assert!(!e.contains('\u{1b}'), "{ready} reaches the terminal");
    }

    let good = r#"{"id": ID, "answers": {"team": {"probs": {"sales": 0.25, "billing": 0.75}}}, "input_tokens": 1}"#;
    std::fs::write(fx.path("reply"), good).unwrap();
    let out = start(json!({}))
        .unwrap()
        .decide([&json!("hi")], &team())
        .unwrap();
    assert_eq!(
        out[0].as_ref().unwrap().answers["team"].choice.as_deref(),
        Some("billing")
    );

    for (from, to) in [
        ("ID", "7"),
        ("team", "other"),
        (r#""team": {"#, r#""other": {"probs": {}}, "team": {"#),
        ("billing", "support"),
        (r#", "billing": 0.75"#, ""),
        (r#""billing": 0.75"#, r#""billing": 0.75, "support": 0.0"#),
        ("0.75", "0.5"),
        (r#"0.25, "billing": 0.75"#, r#"-0.5, "billing": 1.5"#),
        ("0.75", "NaN"),
        ("0.75", "\"0.75\""),
        (r#", "input_tokens": 1"#, ""),
        (
            r#""input_tokens": 1"#,
            r#""input_tokens": 1, "error": {"code": "a", "message": "b"}"#,
        ),
        (r#""input_tokens": 1"#, r#""input_tokens": 1, "extra": 1"#),
        (r#""probs""#, r#""abstain": true, "probs""#),
        (good, "Traceback (most recent call last):"),
    ] {
        let bad = good.replace(from, to);
        assert_ne!(bad, good);
        std::fs::write(fx.path("reply"), &bad).unwrap();
        let worker = start(json!({})).unwrap();
        let e = format!("{:#}", worker.decide([&json!("hi")], &team()).unwrap_err());
        assert!(
            e.contains("sent a reply that lemmata cannot use"),
            "{bad}: {e}"
        );
        assert!(!alive(&fx.worker_pid()), "{bad}: the worker still runs");
        let e = format!("{:#}", worker.decide([&json!("hi")], &team()).unwrap_err());
        assert!(e.contains("has stopped"), "{e}");
    }
}

#[test]
fn a_worker_that_hangs_or_dies_is_reported() {
    let Some(fx) = in_child("a_worker_that_hangs_or_dies_is_reported") else {
        return;
    };
    fx.worker_is(STEERED);
    let mut short = options(true);
    short.request_timeout = Duration::from_millis(300);
    let ask = |worker: &Worker, state: &str| worker.decide([&json!(state)], &team());

    // Far more than a pipe holds, on the pipe that nobody asks for.
    let mut worker = Worker::start(&fx.d3(), &options(true)).unwrap();
    assert!(ask(&worker, "chatty").unwrap()[0].is_ok());

    let e = format!("{:#}", ask(&worker, "die").unwrap_err());
    assert!(
        e.contains("exit status: 3") && e.contains("boom:  out of memory"),
        "{e}"
    );

    worker = Worker::start(&fx.d3(), &short).unwrap();
    let e = format!("{:#}", ask(&worker, "hang").unwrap_err());
    assert!(e.contains("no reply within 300ms"), "{e}");
    assert!(!alive(&fx.worker_pid()), "the worker that hangs still runs");

    // What the model starts goes with it, also when the worker is already dead and cannot end it.
    for last in ["hello", "die"] {
        worker = Worker::start(&fx.d3(), &options(true)).unwrap();
        assert!(ask(&worker, "helper").unwrap()[0].is_ok());
        let helper = std::fs::read_to_string(fx.path("helper")).unwrap();
        assert!(alive(&helper));
        let _ = ask(&worker, last);
        drop(worker);
        assert!(!alive(&fx.worker_pid()));
        assert_ends(&helper, last);
    }
    assert_eq!(private_dirs(&fx.root), 0, "a directory is left behind");

    // Python can need long to end after an error. The kill that follows is lemmata's own, and not
    // the reason that the user needs.
    fx.worker_is(
        "import os, sys, time; print('no memory', file=sys.stderr, flush=True); os.close(1); time.sleep(600)",
    );
    let e = format!("{:#}", Worker::start(&fx.d3(), &options(true)).unwrap_err());
    assert!(
        e.ends_with("ended. The last lines it wrote:\n  no memory"),
        "{e}"
    );

    fx.worker_is("import time; time.sleep(600)");
    let mut slow = options(true);
    slow.start_timeout = Duration::from_millis(300);
    let e = format!("{:#}", Worker::start(&fx.d3(), &slow).unwrap_err());
    assert!(e.contains("no reply within 300ms"), "{e}");
    assert!(!alive(&fx.worker_pid()));
}

#[test]
fn no_worker_outlives_lemmata() {
    const NAME: &str = "no_worker_outlives_lemmata";
    if let Some(root) = std::env::var_os("LEMMATA_TEST_ROOT") {
        // This process is lemmata, and it ends in the middle of a forward pass.
        let fx = Fixture::new(PathBuf::from(root));
        fx.worker_is(STEERED);
        let worker = Worker::start(&fx.d3(), &options(true)).unwrap();
        worker.decide([&json!("helper")], &team()).unwrap()[0]
            .as_ref()
            .unwrap();
        let end = std::env::var("LEMMATA_TEST_END").unwrap();
        std::thread::spawn(move || worker.decide([&json!("hang")], &team()).is_ok());
        std::thread::sleep(Duration::from_millis(200));
        std::fs::write(fx.path("asked"), "").unwrap();
        match end.as_str() {
            "exit" => std::process::exit(0),
            "abort" => std::process::abort(),
            _ => std::thread::sleep(Duration::from_secs(600)),
        }
    }
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipped: no python3");
        return;
    }
    // A release build of lemmata aborts when it panics. A service manager stops both processes
    // at the same moment.
    for end in ["exit", "abort", "kill", "terminate"] {
        let root = temp_root(NAME);
        let mut lemmata: Child = child(NAME, &root)
            .env("LEMMATA_TEST_END", end)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let until = Instant::now() + Duration::from_secs(60);
        while !root.join("asked").exists() {
            assert!(Instant::now() < until, "{end}: the worker did not start");
            std::thread::sleep(Duration::from_millis(20));
        }
        if end == "kill" {
            lemmata.kill().unwrap();
        }
        if end == "terminate" {
            let worker = std::fs::read_to_string(root.join("pid")).unwrap();
            let sent = Command::new("kill")
                .args(["-TERM", worker.trim(), &lemmata.id().to_string()])
                .status()
                .unwrap();
            assert!(sent.success());
        }
        lemmata.wait().unwrap();
        for process in ["pid", "helper"] {
            let pid = std::fs::read_to_string(root.join(process)).unwrap();
            assert_ends(&pid, end);
        }
        assert_eq!(private_dirs(&root), 0, "{end}: a directory is left behind");
        std::fs::remove_dir_all(root).unwrap();
    }
}

#[test]
fn the_worker_scripts_pass_their_self_tests() {
    if Command::new("python3").arg("--version").output().is_err() {
        eprintln!("skipped: no python3");
        return;
    }
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/model/workers");
    for family in ["decision12", "d3", "nemotron", "vega"] {
        let out = Command::new("python3")
            .arg(dir.join(format!("worker_{family}.py")))
            .arg("--self-test")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{family}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// Run the CLI on the model of the fixture: whether it succeeded, and all that it printed.
fn lemmata(fx: &Fixture, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
        .args(args)
        .args(["--device", "cpu", "-c"])
        .arg(fx.d3())
        .output()
        .unwrap();
    let text = [out.stdout, out.stderr].concat();
    (
        out.status.success(),
        String::from_utf8_lossy(&text).into_owned(),
    )
}

#[test]
fn the_cli_runs_a_worker_only_with_the_flag() {
    let Some(fx) = in_child("the_cli_runs_a_worker_only_with_the_flag") else {
        return;
    };
    let classify = |flags: &[&str]| {
        let args = ["classify", "I was charged twice.", "--format", "jsonl"];
        let labels = ["--labels", "sales,billing"];
        lemmata(&fx, &[&args[..], &labels, flags].concat())
    };
    let (ok, out) = classify(&[]);
    assert!(!ok && out.contains("pass --trust-remote-code"), "{out}");
    let (ok, out) = classify(&["--trust-remote-code"]);
    assert!(ok && out.contains(r#""choice":"billing""#), "{out}");
    let folder = format!("from {} in a Python worker", fx.d3().display());
    assert!(out.contains(&folder), "{out}");
    // A setting of lemmata's own models is refused, not ignored.
    for setting in [
        &["--multi-label"][..],
        &["--temperature", "2"],
        &["--chunk-strategy", "sliding-window"],
        &["--max-len", "512"],
        &["--backend", "mock"],
        &["--adapter", "."],
    ] {
        let (ok, out) = classify(&[&["--trust-remote-code"], setting].concat());
        assert!(!ok && out.contains("cannot apply to"), "{setting:?}: {out}");
    }
    // A command that reads the model itself cannot use this one.
    let tree = "schema/banking_hierarchy.json";
    for command in [&["explain"][..], &["taxonomy", "run", "-s", tree, "-t"]] {
        let (ok, out) = lemmata(&fx, &[command, &["I was charged twice."]].concat());
        assert!(
            !ok && out.contains("This command cannot use the model"),
            "{command:?}: {out}"
        );
    }
}

/// `./models` is part of the current folder, so whoever made that folder chose what is in it.
#[test]
fn an_hf_name_never_runs_code_from_the_current_folder() {
    let Some(fx) = in_child("an_hf_name_never_runs_code_from_the_current_folder") else {
        return;
    };
    let run = |home: Option<&str>, args: &[&str]| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_lemmata"));
        cmd.args(args).env_remove("XDG_CACHE_HOME");
        cmd.env_remove("LEMMATA_MODELS_DIR").env_remove("HOME");
        cmd.envs(home.map(|home| ("HOME", fx.path(home))));
        let out = cmd.output().unwrap();
        let text = String::from_utf8([out.stdout, out.stderr].concat()).unwrap();
        (out.status.success(), text)
    };
    let classify = |home: Option<&str>, model: &[&str]| {
        let text = ["classify", "Hi", "--labels", "sales,billing"];
        let flags = ["--device", "cpu", "--trust-remote-code", "-c"];
        run(home, &[&text[..], &flags, model].concat())
    };
    let own = |repo: &str| {
        let name = repo.replace('/', "--");
        fx.path("home/.cache/lemmata/models/hf").join(name)
    };
    let loads = |dir: &Path, commit: &str| {
        let dir = dir.display();
        format!("Loading {REPO}@{} from {dir} in a Python", &commit[..12])
    };
    let name = "hf:vllm-sr/d3-edge";
    let copy = "models/hf/vllm-sr--d3-edge";
    let hint = format!("the copy in {copy} by this name");

    for home in [Some("home"), None] {
        let (ok, out) = classify(home, &[name]);
        assert!(!ok && out.contains(&hint), "{home:?}: {out}");
    }
    let (ok, out) = run(Some("home"), &["models", "inspect", name]);
    assert!(!ok && out.contains(&hint), "{out}");
    // It is not what the name means, so the list shows it by its path.
    let d3 = json!({"auto_map": {"AutoModel": "modeling_d3.D3Model"}});
    let dir = fx.model("vllm-sr/d3-nano", d3);
    std::fs::remove_file(dir.join("model.safetensors")).unwrap(); // the list reads real ones
    let (_, out) = run(Some("home"), &["models", "list", "--json"]);
    let list: Value = serde_json::from_str(&out).unwrap();
    let models = list["models"].as_array().unwrap();
    let listed = |name: &str| models.iter().any(|m| m["model"] == name);
    assert!(listed("models/hf/vllm-sr--d3-nano"), "{out}");
    assert!(!listed("hf:vllm-sr/d3-nano"), "{out}");
    // A built-in name is no folder either, and the parts of `<base>+<adapter>` are read later.
    std::fs::create_dir(fx.path("english")).unwrap();
    std::fs::copy(fx.d3().join("config.json"), fx.path("english/config.json")).unwrap();
    fx.record(&fx.path("english"), REPO, COMMIT);
    for (model, why) in [
        ("english", "laya"),
        ("hf:acme/enc+models", "hf:acme/enc is not in"),
    ] {
        let (ok, out) = classify(Some("home"), &[model]);
        assert!(!ok && out.contains(why), "{model}: {out}");
    }
    assert!(!fx.path("uv.log").exists(), "the code of a folder ran");

    // The user names the folder.
    for model in [&[copy][..], &[name, "--models-dir", "models"]] {
        let (ok, out) = classify(Some("home"), model);
        assert!(ok && out.contains(&loads(&fx.d3(), COMMIT)), "{out}");
    }
    // The user's own download, with other code.
    let commit = "c".repeat(40);
    std::fs::create_dir_all(own(REPO)).unwrap();
    std::fs::copy(fx.d3().join("config.json"), own(REPO).join("config.json")).unwrap();
    std::fs::write(own(REPO).join("modeling_d3.py"), "class D3Model: ok = 1\n").unwrap();
    fx.record(&own(REPO), REPO, &commit);
    let (ok, out) = classify(Some("home"), &[name]);
    assert!(ok && out.contains(&loads(&own(REPO), &commit)), "{out}");

    // Nor does vega-U read its input with a model from there. This one is not the right one.
    let (vega, reader) = ("nandakishorm/vega-U", "Qwen/Qwen3.5-0.8B");
    let dir = fx.model(vega, json!({"model_type": "vega-universal"}));
    std::fs::rename(dir, own(vega)).unwrap();
    let dir = fx.model(reader, json!({"auto_map": {}}));
    let hint = "the copy in models/hf/Qwen--Qwen3.5-0.8B by this name";
    let path = own(vega).display().to_string();
    for (home, model) in [(Some("home"), "hf:nandakishorm/vega-U"), (None, &path)] {
        let (ok, out) = classify(home, &[model]);
        assert!(!ok && out.contains(hint), "{model}: {out}");
    }
    std::fs::create_dir(own(reader)).unwrap();
    std::fs::copy(
        dir.join("model.safetensors"),
        own(reader).join("model.safetensors"),
    )
    .unwrap();
    fx.record(&own(reader), reader, COMMIT);
    let (ok, out) = classify(Some("home"), &["hf:nandakishorm/vega-U"]);
    assert!(ok, "{out}");
}

#[test]
fn no_command_takes_a_workers_model_for_one_of_lemmatas() {
    let Some(fx) = in_child("no_command_takes_a_workers_model_for_one_of_lemmatas") else {
        return;
    };
    let run = |args: &[&str]| {
        let flags = ["--schema", "schema.json", "--trust-remote-code"];
        lemmata(&fx, &[args, &flags].concat())
    };
    let read = |name: &str| -> Value {
        serde_json::from_slice(&std::fs::read(fx.path(name)).unwrap()).unwrap()
    };
    std::fs::write(fx.path("schema.json"), json!(team()).to_string()).unwrap();
    let items: String = (0..8)
        .map(
            |i| json!({"text": format!("Charged {i} times."), "ground_truth": {"team": "billing"}}),
        )
        .map(|item| format!("{item}\n"))
        .collect();
    std::fs::write(fx.path("items.jsonl"), items).unwrap();

    let (ok, out) = run(&["eval", "--file", "items.jsonl", "--min-accuracy", "1"]);
    assert!(ok, "{out}");
    let fit = ["defer", "fit", "--val-data", "items.jsonl"];
    let target = ["--target-accuracy", "0.5", "--confidence", "0.5"];
    let files = ["--export-policy", "policy.json", "--ledger", "ledger.json"];
    let (ok, out) = run(&[&fit[..], &target, &files].concat());
    assert!(ok, "{out}");
    assert_eq!(
        read("ledger.json")["model_spec"],
        fx.d3().display().to_string()
    );
    let mut policy = read("policy.json");
    let model_id = "vllm-sr/d3-edge@bee5e872f75b";
    assert_eq!(policy["checkpoint"], model_id);

    // The accuracy that a policy promises holds only for the model that it was fitted on.
    let route = ["defer", "run", "--text", "Hi", "--policy", "policy.json"];
    let (ok, out) = run(&route);
    assert!(ok && !out.contains("The policy was fitted for"), "{out}");
    policy["checkpoint"] = json!("convaiinnovations/laya");
    std::fs::write(fx.path("policy.json"), policy.to_string()).unwrap();
    let (ok, out) = run(&route);
    let warning = "fitted for convaiinnovations/laya, not vllm-sr/d3-edge@bee5e872f75b";
    assert!(ok && out.contains(warning), "{out}");

    // Nor do the prediction sets of one commit fit another.
    let fit = ["conformal", "fit", "--file", "items.jsonl"];
    let (ok, out) = run(&[&fit[..], &["--output", "sets.json"]].concat());
    assert!(ok, "{out}");
    assert_eq!(read("sets.json")["model"], model_id);
    let predict = ["conformal", "predict", "--text", "Hi"];
    let predict = [&predict[..], &["--profile", "sets.json"]].concat();
    let (ok, out) = run(&predict);
    assert!(ok, "{out}");
    fx.record(&fx.d3(), "vllm-sr/d3-edge", &"c".repeat(40));
    let (ok, out) = run(&predict);
    assert!(
        !ok && out.contains("was fitted with vllm-sr/d3-edge@bee5"),
        "{out}"
    );

    // A timing names lemmata's own device, memory, and token budgets.
    for command in [&["bench"][..], &["eval", "--iterations", "1"]] {
        let (ok, out) = run(&[command, &["--file", "items.jsonl"]].concat());
        assert!(!ok && out.contains("times only the models"), "{out}");
    }
}
