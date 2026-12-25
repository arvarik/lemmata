//! `lemmata models` from the command line, against a mock Hugging Face Hub on 127.0.0.1.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use lemmata::engine::cache::compute_schema_hash;
use lemmata::engine::dataset::sha256_hex;
use lemmata::engine::primitives::Schema;
use lemmata::engine::save_checkpoint_calibration_at;
use lemmata::model::{Checkpoint, TRAINING_MANIFEST_VERSION};
use serde_json::{Value, json};

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const PUSHED: &str = "89abcdef0123456789abcdef0123456789abcdef";
const TOKEN: &str = "hf_neverShowThisToken";
const WEIGHTS: &str = "model.safetensors";
/// Where the base model was on the computer that trained the fine-tune.
const LOCAL: &str = "/home/someone/models/base";

// --- the mock servers --------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Request {
    /// The method and the path: `GET /api/whoami-v2`.
    what: String,
    query: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

impl Request {
    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).unwrap()
    }
}

/// The status, the `ETag`, and the body.
struct Reply(u16, String, Vec<u8>);

fn ok(body: Value) -> Reply {
    Reply(200, String::new(), body.to_string().into_bytes())
}

fn status(code: u16) -> Reply {
    Reply(code, String::new(), Vec::new())
}

struct Server {
    url: String,
    log: Arc<Mutex<Vec<Request>>>,
}

impl Server {
    fn start(answer: impl Fn(&Request) -> Reply + Send + Sync + 'static) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let log = Arc::new(Mutex::new(Vec::new()));
        let (answer, seen) = (Arc::new(answer), log.clone());
        std::thread::spawn(move || {
            for mut stream in listener.incoming().flatten() {
                let (answer, seen) = (answer.clone(), seen.clone());
                std::thread::spawn(move || {
                    let request = read_request(&stream);
                    seen.lock().unwrap().push(request.clone());
                    let Reply(code, etag, body) = answer(&request);
                    let size = body.len();
                    let head = format!(
                        "HTTP/1.1 {code} X\r\nETag: {etag}\r\nContent-Length: {size}\r\nConnection: close\r\n\r\n"
                    );
                    let _ = stream.write_all(&[head.as_bytes(), &body].concat());
                });
            }
        });
        Self { url, log }
    }

    /// The requests since the last call.
    fn take(&self) -> Vec<Request> {
        std::mem::take(&mut self.log.lock().unwrap())
    }
}

fn read_request(stream: &TcpStream) -> Request {
    let mut reader = BufReader::new(stream);
    let mut lines = Vec::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        match line.trim_end() {
            "" => break,
            line => lines.push(line.to_string()),
        }
    }
    let headers: BTreeMap<String, String> = lines[1..]
        .iter()
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.to_ascii_lowercase(), value.trim().to_string()))
        .collect();
    assert!(!headers.contains_key("transfer-encoding"), "{headers:?}");
    let size = headers.get("content-length");
    let mut body = vec![0; size.map_or(0, |n| n.parse().unwrap())];
    reader.read_exact(&mut body).unwrap();
    let url = lines[0].trim_end_matches(" HTTP/1.1");
    let (what, query) = url.split_once('?').unwrap_or((url, ""));
    Request {
        what: what.into(),
        query: query.into(),
        headers,
        body,
    }
}

/// The repo `org/new` on the Hub, as far as `push` sees it.
#[derive(Default)]
struct Repo {
    /// `None` until someone creates it.
    private: Option<bool>,
    /// The Hub makes a new repo public, whatever the request says.
    ignores_private: bool,
    files: Vec<String>,
    /// What the token may do.
    role: &'static str,
    /// The size of a part, when the storage server wants parts.
    part: Option<u64>,
    /// A file that the repo's .gitignore names.
    ignored: &'static str,
}

/// The Hub with `repo`, and the storage server that gets its large files.
fn hub_with(repo: Repo) -> (Server, Server) {
    let storage = Server::start(|r| Reply(200, format!("\"etag of {}\"", r.query), Vec::new()));
    let (url, repo) = (storage.url.clone(), Mutex::new(repo));
    let hub = Server::start(move |r| answer(&mut repo.lock().unwrap(), &url, r));
    (hub, storage)
}

fn answer(repo: &mut Repo, storage: &str, r: &Request) -> Reply {
    if r.headers.get("authorization") != Some(&format!("Bearer {TOKEN}")) {
        return status(401);
    }
    let list = |key: &str| r.json()[key].as_array().unwrap().clone();
    match r.what.as_str() {
        "GET /api/whoami-v2" => ok(json!({"auth": {"accessToken": {"role": repo.role}}})),
        "GET /api/models/org/new" if repo.private.is_none() => status(404),
        "GET /api/models/org/new" | "GET /api/models/org/new/revision/main" => {
            let files = repo
                .files
                .iter()
                .map(|f| json!({"rfilename": f, "size": 1}));
            ok(
                json!({"sha": COMMIT, "private": repo.private, "siblings": files.collect::<Vec<_>>()}),
            )
        }
        "POST /api/repos/create" => {
            let private = r.json()["visibility"] == "private";
            repo.private = Some(private && !repo.ignores_private);
            ok(json!({}))
        }
        "POST /api/models/org/new/preupload/main" => {
            let files = list("files").into_iter().map(|f| {
                let is_large = f["path"].as_str().unwrap().ends_with(".safetensors");
                json!({"path": f["path"], "uploadMode": if is_large { "lfs" } else { "regular" },
                       "shouldIgnore": f["path"] == repo.ignored})
            });
            ok(json!({"files": files.collect::<Vec<_>>()}))
        }
        "POST /org/new.git/info/lfs/objects/batch" => {
            let objects = list("objects").into_iter().map(|mut object| {
                // The Hub has what an earlier commit put there.
                if !repo.files.is_empty() {
                    return object;
                }
                let mut header = json!({});
                if let Some(part) = repo.part {
                    header["chunk_size"] = part.to_string().into();
                    for n in 1..=object["size"].as_u64().unwrap().div_ceil(part) {
                        header[n.to_string()] = format!("{storage}/object?part-{n}").into();
                    }
                }
                let verify = format!("http://{}/verify", r.headers["host"]);
                object["actions"] = json!({"verify": {"href": verify},
                    "upload": {"href": format!("{storage}/object?whole"), "header": header}});
                object
            });
            ok(json!({"objects": objects.collect::<Vec<_>>()}))
        }
        "POST /verify" => ok(json!({})),
        "POST /api/models/org/new/commit/main" => {
            repo.files = committed(r).into_keys().collect();
            ok(json!({"commitOid": PUSHED}))
        }
        _ => status(400),
    }
}

/// The files in a commit request.
fn committed(request: &Request) -> BTreeMap<String, Value> {
    let lines = request
        .body
        .split(|b| *b == b'\n')
        .filter(|l| !l.is_empty());
    let lines: Vec<Value> = lines.map(|l| serde_json::from_slice(l).unwrap()).collect();
    assert_eq!(lines[0]["key"], "header");
    let files = lines[1..].iter().map(|line| &line["value"]);
    files
        .map(|file| (file["path"].as_str().unwrap().to_string(), file.clone()))
        .collect()
}

fn from_base64(text: &str) -> Vec<u8> {
    let digits = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let (mut out, mut bits, mut have) = (Vec::new(), 0u32, 0);
    for c in text.bytes().filter(|c| *c != b'=') {
        bits = bits << 6 | digits.iter().position(|d| *d == c).unwrap() as u32;
        have += 6;
        if have >= 8 {
            have -= 8;
            out.push((bits >> have) as u8);
        }
    }
    out
}

type Files = BTreeMap<String, Vec<u8>>;

/// The Hub with the public repo `org/model`, which has these files.
fn hub_of(files: BTreeMap<&'static str, Vec<u8>>) -> Server {
    let files = files.into_iter().map(|(name, body)| (name.into(), body));
    hub_at(Arc::new(Mutex::new((COMMIT.into(), files.collect()))))
}

/// The same, with a commit and files that the test can change.
fn hub_at(repo: Arc<Mutex<(String, Files)>>) -> Server {
    Server::start(move |r| {
        let (commit, files) = &*repo.lock().unwrap();
        if r.what.starts_with("GET /api/models/org/model/revision/") {
            let siblings = files.iter().map(|(name, body)| {
                let lfs = json!({"sha256": sha256_hex(body)});
                json!({"rfilename": name, "size": body.len(),
                       "lfs": name.ends_with(".safetensors").then_some(lfs)})
            });
            return ok(
                json!({"sha": commit, "private": false, "gated": false, "downloads": 7,
                "pipeline_tag": "zero-shot-classification", "cardData": {"license": "mit"},
                "siblings": siblings.collect::<Vec<_>>()}),
            );
        }
        let name = r
            .what
            .strip_prefix(&format!("GET /org/model/resolve/{commit}/"));
        match name.and_then(|name| files.get(name)) {
            Some(body) => Reply(200, String::new(), body.clone()),
            None => status(404),
        }
    })
}

// --- the computer of a user --------------------------------------------------------------------

/// A user with a home, a model directory, and a Hugging Face directory of their own.
struct User {
    root: PathBuf,
    hub: String,
    token: &'static str,
}

impl User {
    fn new(test: &str, hub: &Server) -> Self {
        let root =
            std::env::temp_dir().join(format!("lemmata_models_{test}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("home")).unwrap();
        Self {
            root,
            hub: hub.url.clone(),
            token: TOKEN,
        }
    }

    fn path(&self, name: &str) -> PathBuf {
        self.root.join(name)
    }

    /// The exit code of `lemmata models`, its output, and its messages.
    fn run(&self, args: &[&str]) -> (Option<i32>, String, String) {
        self.lemmata(&[&["models"], args].concat())
    }

    fn lemmata(&self, args: &[&str]) -> (Option<i32>, String, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
            .env_remove("HF_HUB_CACHE")
            .env_remove("XDG_CACHE_HOME")
            .env("HOME", self.path("home"))
            .env("HF_HOME", self.path("hf"))
            .env("HF_TOKEN", self.token)
            .env("HF_ENDPOINT", &self.hub)
            .env("LEMMATA_MODELS_DIR", self.path("models"))
            .current_dir(&self.root)
            .args(args)
            .output()
            .unwrap();
        let [stdout, stderr] = [out.stdout, out.stderr].map(|b| String::from_utf8(b).unwrap());
        let printed = format!("{stdout}{stderr}");
        assert!(!printed.contains(TOKEN), "{args:?}");
        // A terminal acts on a control character, and a config.json can hold one.
        assert!(!printed.contains('\u{1b}'), "{args:?}: {printed:?}");
        (out.status.code(), stdout, stderr)
    }

    /// The output of `lemmata models`, or its error message.
    fn models(&self, args: &[&str]) -> Result<String, String> {
        match self.run(args) {
            (Some(0), stdout, _) => Ok(stdout),
            (_, _, stderr) => Err(stderr),
        }
    }

    fn json(&self, args: &[&str]) -> Value {
        let out = self.models(&[args, &["--json"]].concat()).unwrap();
        serde_json::from_str(&out).unwrap()
    }
}

impl Drop for User {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn write(path: &Path, body: impl AsRef<[u8]>) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, body).unwrap();
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

/// Every file below `dir`, except the lock.
fn tree(dir: &Path) -> Files {
    let mut found = BTreeMap::new();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let (path, name) = (entry.path(), entry.file_name().into_string().unwrap());
        if path.is_dir() {
            let below = tree(&path).into_iter();
            found.extend(below.map(|(file, body)| (format!("{name}/{file}"), body)));
        } else if name != ".lemmata.lock" {
            found.insert(name, std::fs::read(&path).unwrap());
        }
    }
    found
}

fn names(dir: &Path) -> Vec<String> {
    tree(dir).into_keys().collect()
}

/// A safetensors file of one F32 tensor.
fn safetensors(name: &str, shape: &[usize]) -> Vec<u8> {
    let size = 4 * shape.iter().product::<usize>();
    let header = json!({name: {"dtype": "F32", "shape": shape, "data_offsets": [0, size]}});
    let header = header.to_string();
    let data: Vec<u8> = (0..size).map(|i| (i / 1000) as u8).collect();
    [
        &(header.len() as u64).to_le_bytes(),
        header.as_bytes(),
        &data,
    ]
    .concat()
}

/// A ModernBERT with this architecture and weight, and files that lemmata never downloads.
fn modernbert(architecture: &str, weight: &str) -> BTreeMap<&'static str, Vec<u8>> {
    encoder("modernbert", 8192, architecture, weight)
}

fn encoder(
    model_type: &str,
    positions: usize,
    architecture: &str,
    weight: &str,
) -> BTreeMap<&'static str, Vec<u8>> {
    let config = json!({"model_type": model_type, "architectures": [architecture],
        "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 1, "vocab_size": 100,
        "max_position_embeddings": positions,
        "id2label": {"0": "entailment", "1": "not_entailment"}});
    BTreeMap::from([
        ("config.json", config.to_string().into_bytes()),
        ("tokenizer.json", b"{}".to_vec()),
        ("tokenizer_config.json", b"{ }".to_vec()),
        (WEIGHTS, safetensors(weight, &[2, 8])),
        ("README.md", b"# A model".to_vec()),
        ("modeling.py", b"raise SystemExit".to_vec()),
    ])
}

fn nli() -> BTreeMap<&'static str, Vec<u8>> {
    modernbert("ModernBertForSequenceClassification", "classifier.weight")
}

fn write_all(dir: &Path, files: &BTreeMap<&'static str, Vec<u8>>) {
    for (name, body) in files {
        write(&dir.join(name), body);
    }
}

/// The questions of the fine-tune. One option looks like a path.
fn schema() -> Value {
    json!({"refund": {"type": "choice", "instructions": "Where to?",
                      "criteria": {"/billing/refund": null, "a|b": "both"}},
           "tool": {"type": "rank", "instructions": "Which tool?", "candidates_field": "tools"}})
}

/// An adapter as train.py leaves it. PEFT writes the base's local path into two of its files.
/// Returns the weights.
fn fine_tune(dir: &Path) -> Vec<u8> {
    let weights = safetensors("base_model.model.x.lora_A.weight", &[75_000]);
    let calibration = json!({"checkpoint": LOCAL, "temperature": 1.5}).to_string();
    let base = Checkpoint::ModernBertNli;
    let run_schema = dir.with_extension("schema.json");
    write(&run_schema, schema().to_string());
    let manifest = json!({
        "manifest_version": TRAINING_MANIFEST_VERSION, "run_id": "ft_v1", "status": "completed",
        "base_model": {"checkpoint_slug": base.short_name(), "repo_id": base.repo_id(),
                       "hf_revision": COMMIT, "max_len": 256},
        "schema": {"schema_sha256": compute_schema_hash(&Schema::load(&run_schema).unwrap().entries),
                   "questions": {"refund": {"type": "choice", "num_options": 2},
                                 "tool": {"type": "rank", "num_options": 1}}},
        "dataset_provenance": {"train": {"rows": 120}},
        "method": {"mode": "lora"},
        "hyperparameters": {"python": "/home/someone/venv/bin/python"},
        "results": {"val_pre_train": {"accuracy": 0.5}, "val_best_raw": {"accuracy": 0.75}},
        "artifacts": {"adapter_safetensors_sha256": sha256_hex(&weights),
                      "calibration_sha256": sha256_hex(calibration.as_bytes())}});
    let config = json!({"peft_type": "LORA", "r": 4, "lora_alpha": 8.0,
                        "base_model_name_or_path": LOCAL});
    let card = format!(
        "---\nbase_model: {LOCAL}\n---\n# Model Card for Model ID\n\n<!-- Provide a quick summary of what the model is/does. -->\n"
    );
    write(&dir.join("adapter_model.safetensors"), &weights);
    write(&dir.join("adapter_config.json"), config.to_string());
    write(&dir.join("lemmata_calibration.json"), calibration);
    write(&dir.join("training_manifest.json"), manifest.to_string());
    write(&dir.join("README.md"), card);
    write(&dir.join("metrics_history.jsonl"), "{\"step\": 1}\n");
    // The hash of one training row.
    write(&dir.join("trained_inputs.sha256.bin"), [7; 8]);
    weights
}

// --- push --------------------------------------------------------------------------------------

#[test]
fn a_push_without_yes_shows_the_files_and_sends_nothing() {
    let (hub, _) = hub_with(Repo::default());
    let user = User::new("dry", &hub);
    let dir = user.path("ft");
    fine_tune(&dir);
    let push = ["push", dir.to_str().unwrap(), "--repo", "org/new"];

    let plan = user.json(&push);
    assert_eq!(plan["dry_run"], true);
    assert_eq!(plan["access"], "private");
    assert_eq!(plan["commit"], Value::Null);
    let files = plan["files"].as_array().unwrap();
    let name = |f: &Value| f["name"].as_str().unwrap().to_string();
    assert_eq!(
        files.iter().map(name).collect::<Vec<_>>(),
        [
            "adapter_config.json",
            "adapter_model.safetensors",
            "lemmata_calibration.json",
            "training_manifest.json",
            "README.md"
        ]
    );
    let sizes = files.iter().map(|f| f["size"].as_u64().unwrap());
    assert_eq!(plan["total_bytes"], sizes.sum::<u64>());
    assert_eq!(
        plan["not_sent"],
        json!(["metrics_history.jsonl", "trained_inputs.sha256.bin"])
    );

    assert_eq!(plan["has_schema"], false);
    let text = user.models(&[&push[..], &["--dry-run"]].concat()).unwrap();
    assert!(
        text.contains("the schema file of the run with --schema"),
        "{text}"
    );
    assert!(
        text.contains("Nothing was sent. Run it again with --yes"),
        "{text}"
    );
    assert!(hub.take().is_empty());
}

#[test]
fn a_push_creates_a_private_repo_and_sends_the_model_without_local_paths() {
    for part in [None, Some(100_000)] {
        let (hub, storage) = hub_with(Repo {
            role: "write",
            part,
            ..Repo::default()
        });
        let user = User::new("push", &hub);
        let dir = user.path("ft");
        let weights = fine_tune(&dir);
        write(&user.path("s.json"), schema().to_string());
        let before = tree(&dir);
        let folder = dir.to_str().unwrap();
        let push = [
            "push", folder, "--repo", "org/new", "--schema", "s.json", "--yes",
        ];

        let done = user.json(&push);
        assert_eq!(
            (&done["commit"], &done["access"]),
            (&json!(PUSHED), &json!("private"))
        );
        assert_eq!(done["files"].as_array().unwrap().len(), 6);
        let requests = hub.take();
        let steps: Vec<&str> = requests.iter().map(|r| r.what.as_str()).collect();
        assert_eq!(
            steps,
            [
                "GET /api/whoami-v2",
                "GET /api/models/org/new",
                "POST /api/repos/create",
                "GET /api/models/org/new/revision/main",
                "POST /api/models/org/new/preupload/main",
                "POST /org/new.git/info/lfs/objects/batch",
                "POST /verify",
                "POST /api/models/org/new/commit/main",
            ]
        );
        assert_eq!(
            requests[2].json(),
            json!({"name": "new", "organization": "org", "type": "model", "visibility": "private"})
        );

        // The storage server gets the weights, and never the token.
        let mut sent = storage.take();
        assert!(
            sent.iter()
                .all(|r| !r.headers.contains_key("authorization"))
        );
        if part.is_some() {
            let end = sent.pop().unwrap();
            assert_eq!(end.what, "POST /object");
            let part = |n: u8| json!({"partNumber": n, "etag": format!("\"etag of part-{n}\"")});
            assert_eq!(
                end.json()["parts"],
                json!([part(1), part(2), part(3), part(4)])
            );
        }
        assert!(sent.iter().all(|r| r.what == "PUT /object"));
        assert_eq!(
            sent.iter().flat_map(|r| r.body.clone()).collect::<Vec<_>>(),
            weights
        );

        // What the Hub now has is a model that works, and it does not say who trained it.
        let there = user.path("there");
        for (name, file) in committed(requests.last().unwrap()) {
            let body = match file["oid"].as_str() {
                Some(oid) => {
                    assert_eq!(oid, sha256_hex(&weights));
                    weights.clone()
                }
                None => from_base64(file["content"].as_str().unwrap()),
            };
            assert!(
                !String::from_utf8_lossy(&body).contains("someone"),
                "{name}"
            );
            write(&there.join(name), body);
        }
        let (config, manifest) = (
            read_json(&there.join("adapter_config.json")),
            read_json(&there.join("training_manifest.json")),
        );
        let base = Checkpoint::ModernBertNli.repo_id();
        assert_eq!(config["base_model_name_or_path"], base);
        assert_eq!(manifest["hyperparameters"]["python"], "python");
        assert_eq!(
            manifest["artifacts"]["calibration_sha256"],
            sha256_hex(&tree(&there)["lemmata_calibration.json"])
        );
        assert_eq!(
            manifest["schema"],
            read_json(&dir.join("training_manifest.json"))["schema"]
        );
        let card = String::from_utf8(tree(&there)["README.md"].clone()).unwrap();
        for text in [
            &format!("base_model: {base}\n"),
            "library_name: peft\n",
            "| refund | choice | /billing/refund; a\\|b: both |",
            "| tool | rank | - |",
            "| accuracy | 0.5000 | 0.7500 |",
            "lemmata models download hf:org/new",
        ] {
            assert!(card.contains(text), "{text}: {card}");
        }
        assert_eq!(read_json(&there.join("schema.json")), schema());
        assert_eq!(tree(&dir), before, "a push only reads the folder");

        // The second time, the Hub has the weights, and its README.md stays as it is.
        let done = user.json(&push);
        assert_eq!(done["files"].as_array().unwrap().len(), 5);
        assert!(storage.take().is_empty());
        let requests = hub.take();
        assert!(!requests.iter().any(|r| r.what.ends_with("/create")));
        assert!(!committed(requests.last().unwrap()).contains_key("README.md"));
    }
}

#[test]
fn an_unsafe_push_is_refused_before_a_file_is_sent() {
    let refused = |repo: Repo, token, change: &dyn Fn(&Path), want: &str| {
        let (hub, storage) = hub_with(repo);
        let mut user = User::new("refused", &hub);
        user.token = token;
        let dir = user.path("ft");
        fine_tune(&dir);
        write(&user.path("s.json"), schema().to_string());
        change(&dir);
        let folder = dir.to_str().unwrap();
        let push = [
            "push", folder, "--repo", "org/new", "--schema", "s.json", "--yes",
        ];
        let error = user.models(&push).unwrap_err();
        assert!(error.contains(want), "{want}: {error}");
        assert!(storage.take().is_empty(), "{want}");
        let asked = hub.take();
        let sends = |r: &Request| r.what.contains("/lfs/") || r.what.contains("/commit/");
        assert!(!asked.iter().any(sends), "{want}: {asked:?}");
        asked.len()
    };
    let new = || Repo {
        role: "write",
        ..Repo::default()
    };
    let same = |_: &Path| {};

    // The folder and the token are checked before the first request.
    for (file, want) in [
        (
            "train.jsonl",
            "holds train.jsonl, which can be training data",
        ),
        (
            "data/rows.csv",
            "holds data/rows.csv, which can be training data",
        ),
        ("r1.answers.jsonl", "holds r1.answers.jsonl, which can be"),
    ] {
        let asked = refused(new(), TOKEN, &|dir| write(&dir.join(file), "{}"), want);
        assert_eq!(asked, 0, "{file}");
    }
    let manifest = "training_manifest.json";
    let forget = |dir: &Path| std::fs::remove_file(dir.join(manifest)).unwrap();
    let damage = |dir: &Path| write(&dir.join("adapter_model.safetensors"), "weights");
    let stop = |dir: &Path| {
        let mut doc = read_json(&dir.join(manifest));
        doc["status"] = "failed".into();
        write(&dir.join(manifest), doc.to_string());
    };
    let other = |dir: &Path| {
        let question = json!({"refund": {"type": "noul", "instructions": "A refund?"}});
        write(&dir.with_file_name("s.json"), question.to_string());
    };
    assert_eq!(
        refused(new(), TOKEN, &other, "is not the schema that this"),
        0
    );
    let link = |dir: &Path| {
        let secret = dir.with_file_name("secret.txt");
        write(&secret, "a private key");
        std::os::unix::fs::symlink(&secret, dir.join("vocab.txt")).unwrap();
    };
    assert_eq!(refused(new(), TOKEN, &link, "is a link to a file"), 0);
    // The user wrote the text, and PEFT's header is still there.
    let half = |dir: &Path| {
        let card = format!("---\nbase_model: {LOCAL}\n---\n# Refunds\n");
        write(&dir.join("README.md"), card);
    };
    assert_eq!(refused(new(), TOKEN, &half, "names a path on this"), 0);
    let not_ours = "is not a model that lemmata fine-tuned";
    assert_eq!(refused(new(), TOKEN, &forget, not_ours), 0);
    assert_eq!(refused(new(), TOKEN, &damage, "is not a complete model"), 0);
    assert_eq!(refused(new(), TOKEN, &stop, "status is 'failed'"), 0);
    let no_token = "needs a Hugging Face token with write access";
    assert_eq!(refused(new(), "", &same, no_token), 0);
    let reader = Repo {
        role: "read",
        ..Repo::default()
    };
    assert_eq!(refused(reader, TOKEN, &same, "can only read"), 1);

    // A repo that everybody can read, also when it should have been private.
    let public = Repo {
        private: Some(false),
        ..new()
    };
    refused(public, TOKEN, &same, "is public, so nothing was sent");
    let surprise = Repo {
        ignores_private: true,
        ..new()
    };
    refused(surprise, TOKEN, &same, "is public, so nothing was sent");
    // With --public, it is what the user asked for.
    let (hub, _storage) = hub_with(new());
    let user = User::new("public", &hub);
    fine_tune(&user.path("ft"));
    let done = user.json(&["push", "ft", "--repo", "org/new", "--public", "--yes"]);
    assert_eq!(done["access"], "public");
    let asked = hub.take();
    let create = asked.iter().find(|r| r.what.ends_with("/create"));
    assert_eq!(create.unwrap().json()["visibility"], "public");

    // A repo that would hold a mix of two models, or a part of one.
    let other = Repo {
        private: Some(true),
        files: vec![WEIGHTS.into()],
        ..new()
    };
    refused(other, TOKEN, &same, "would mix two models");
    let ignores = Repo {
        ignored: manifest,
        ..new()
    };
    refused(ignores, TOKEN, &same, "leaves out training_manifest.json");
}

// --- import, list, and inspect -----------------------------------------------------------------

/// `hf download` keeps files as blobs, and links to them from a commit's snapshot. Returns that.
fn hf_cache(hf_home: &Path, files: &BTreeMap<&'static str, Vec<u8>>) -> PathBuf {
    let repo = hf_home.join("hub/models--org--model");
    let snapshot = repo.join("snapshots").join(COMMIT);
    write(&repo.join("refs/main"), COMMIT);
    std::fs::create_dir_all(&snapshot).unwrap();
    for (name, body) in files {
        // A small file has its Git blob id, which is shorter.
        let blob = &sha256_hex(body)[..if *name == WEIGHTS { 64 } else { 40 }];
        write(&repo.join("blobs").join(blob), body);
        symlink(Path::new("../../blobs").join(blob), snapshot.join(name)).unwrap();
    }
    snapshot
}

#[test]
fn import_copies_a_model_from_the_hugging_face_cache_and_pins_its_commit() {
    let hub = Server::start(|_| status(500));
    let user = User::new("cache", &hub);
    let snapshot = hf_cache(&user.path("hf"), &nli());
    let before = tree(&user.path("hf"));

    let done = user.json(&["import", "hf:org/model"]);
    let home = user.path("models/hf/org--model");
    assert_eq!(done["path"], home.to_str().unwrap());
    let record = read_json(&home.join("lemmata_source.json"));
    assert_eq!(done["source"], record);
    assert_eq!(record["repo_id"], "org/model");
    assert_eq!(record["revision"], COMMIT);
    assert_eq!(record["files"][WEIGHTS], sha256_hex(&nli()[WEIGHTS]));
    let copied = [
        "config.json",
        "lemmata_source.json",
        WEIGHTS,
        "tokenizer.json",
        "tokenizer_config.json",
    ];
    assert_eq!(names(&home), copied);
    // A link would let `calibrate` write into the cache.
    assert!(copied.iter().all(|name| !home.join(name).is_symlink()));

    let list = user.json(&["list"]);
    assert!(list["device"].as_str().is_some_and(|s| !s.is_empty()));
    let models = list["models"].as_array().unwrap();
    let model = models
        .iter()
        .find(|m| m["model"] == "hf:org/model")
        .unwrap();
    assert_eq!(model["installed"], true);
    assert_eq!(model["revision"], COMMIT);

    // The folder of the snapshot says the same, so it needs no name. Its place is taken now.
    let snapshot = snapshot.to_str().unwrap();
    assert_eq!(user.json(&["import", snapshot])["source"], record);
    let other = user.models(&["import", snapshot, "--as", "hf:org/other"]);
    assert!(
        other
            .unwrap_err()
            .contains("holds hf:org/model, not hf:org/other")
    );
    let itself = user.models(&["import", home.to_str().unwrap()]);
    assert!(
        itself
            .unwrap_err()
            .contains("is the model's directory already")
    );
    assert_eq!(tree(&user.path("hf")), before, "the cache is only read");

    // The cache names the weights by their SHA-256.
    std::fs::remove_dir_all(&home).unwrap();
    let blob = Path::new(snapshot).join(WEIGHTS).canonicalize().unwrap();
    write(&blob, safetensors("classifier.weight", &[8, 2]));
    let damaged = user.models(&["import", "hf:org/model"]).unwrap_err();
    assert!(damaged.contains("does not have the SHA-256"), "{damaged}");
    assert!(names(&home).is_empty(), "{:?}", names(&home));
    assert!(hub.take().is_empty());
}

#[test]
fn a_folder_without_a_record_needs_a_name_and_a_commit() {
    let hub = Server::start(|_| status(500));
    let user = User::new("folder", &hub);
    write_all(&user.path("plain"), &nli());
    let import = |args: &[&str]| user.models(&[&["import", "plain"], args].concat());
    for (args, want) in [
        (&[][..], "does not say where it came from"),
        (
            &["--as", "hf:org/a"],
            "does not say which commit of hf:org/a",
        ),
        (
            &["--as", "hf:org/a", "--revision", "main"],
            "is not a commit",
        ),
        (&["--as", "english", "--revision", COMMIT], "not english"),
    ] {
        let error = import(args).unwrap_err();
        assert!(error.contains(want), "{want}: {error}");
    }
    assert!(names(&user.path("models")).is_empty());

    // A record from someone else cannot send the files out of the model directory.
    for folder in ["../../../escaped", user.path("escaped").to_str().unwrap()] {
        let record = json!({"schema_version": 1, "repo_id": "org/a", "subfolder": folder,
            "revision": COMMIT, "downloaded_at_utc": "", "files": {}});
        write(&user.path("plain/lemmata_source.json"), record.to_string());
        let error = import(&[]).unwrap_err();
        assert!(error.contains("does not say where it came from"), "{error}");
    }
    assert!(!user.path("escaped").exists());

    import(&["--as", "hf:org/a", "--revision", COMMIT]).unwrap();
    let record = read_json(&user.path("models/hf/org--a/lemmata_source.json"));
    assert_eq!(
        (&record["repo_id"], &record["revision"]),
        (&json!("org/a"), &json!(COMMIT))
    );

    let missing = user.models(&["import", "no/such/folder"]).unwrap_err();
    assert!(
        missing.contains("There is no folder no/such/folder"),
        "{missing}"
    );
    let missing = user.models(&["import", "hf:org/b"]).unwrap_err();
    assert!(
        missing.contains("cache does not have hf:org/b at 'main'"),
        "{missing}"
    );
}

#[test]
fn inspect_shows_what_a_model_is_and_which_commands_take_it() {
    let hub = Server::start(|_| status(500));
    let user = User::new("inspect", &hub);
    let nli_dir = user
        .path("models")
        .join(Checkpoint::ModernBertNli.home_subdir());
    write_all(&nli_dir, &nli());
    let encoder = modernbert(
        "ModernBertForMaskedLM",
        "model.embeddings.tok_embeddings.weight",
    );
    write_all(&user.path("models/hf/org--base"), &encoder);
    fine_tune(&user.path("ft"));
    // Whether each group of commands works: scoring, `finetune run`, `finetune merge`, and `push`.
    let works = |model: &Value| -> Vec<bool> {
        let groups = model["commands"].as_array().unwrap();
        groups
            .iter()
            .map(|g| g["works"].as_bool().unwrap())
            .collect()
    };

    let model = user.json(&["inspect", "modernbert-nli"]);
    assert_eq!(model, user.json(&["inspect", "-c", "modernbert-nli"]));
    assert_eq!(model["family"], "modernbert");
    assert_eq!(model["head"], "pairwise_nli_cross_encoder");
    assert_eq!(model["parameters"], 16);
    assert_eq!(model["weights_bytes"], nli()[WEIGHTS].len());
    assert_eq!(model["dtypes"], json!({"F32": 1}));
    assert_eq!(
        (&model["max_length"], &model["max_length_limit"]),
        (&json!(512), &json!(8192))
    );
    assert_eq!(works(&model), [true, true, false, false]);

    let model = user.json(&["inspect", "org/base"]);
    assert_eq!(model["model"], "hf:org/base");
    assert_eq!(model["head"], Value::Null);
    assert_eq!(works(&model), [false, true, false, false]);

    let model = user.json(&["inspect", "ft"]);
    assert_eq!(model["path"], nli_dir.to_str().unwrap());
    assert_eq!(model["max_length"], 256);
    let tune = &model["fine_tune"];
    assert_eq!(
        (&tune["run_id"], &tune["rank"]),
        (&json!("ft_v1"), &json!(4))
    );
    assert_eq!(tune["questions"], json!(["refund", "tool"]));
    assert_eq!(works(&model), [true, false, true, true]);

    // lemmata does not know this one, so it shows what is in the files, and no guesses.
    let config = json!({"model_type": "chat\u{1b}", "architectures": ["\u{1b}Chat"],
        "text_config": {"max_position_embeddings": 9000}});
    let chat = user.path("models/hf/org--chat");
    write(&chat.join("config.json"), config.to_string());
    write(&chat.join("a.safetensors"), "a shard");
    let (code, model, _) = user.run(&["inspect", "hf:org/chat", "--json"]);
    let model: Value = serde_json::from_str(&model).unwrap();
    assert_eq!(code, Some(1));
    assert_eq!(model["missing_files"], json!([WEIGHTS, "tokenizer.json"]));
    assert_eq!(model["family"], "chat");
    for key in ["head", "parameters", "max_length", "max_length_limit"] {
        assert_eq!(model[key], Value::Null, "{key}");
    }
    assert_eq!(works(&model), [false; 4]);
    for args in [["models", "inspect"], ["inspect", "-c"], ["info", "-c"]] {
        user.lemmata(&[&args[..], &["models/hf/org--chat"]].concat());
    }
    // It knows this one, but it reads weights from one file only.
    let shards = user.path("models/hf/org--shards");
    write_all(&shards, &nli());
    std::fs::rename(shards.join(WEIGHTS), shards.join("a.safetensors")).unwrap();
    assert_eq!(user.run(&["inspect", "hf:org/shards"]).0, Some(1));
    let list = user.json(&["list"]);
    assert!(list["device"].as_str().is_some_and(|s| !s.is_empty()));
    let models = list["models"].as_array().unwrap();
    for name in ["hf:org/chat", "hf:org/shards"] {
        let model = models.iter().find(|m| m["model"] == name).unwrap();
        for key in ["parameters", "context_window", "runs_in"] {
            assert_eq!(model[key], Value::Null, "{name}: {key}");
        }
    }

    let missing = user.models(&["inspect", "eurobert"]).unwrap_err();
    assert!(
        missing.contains("lemmata models download eurobert"),
        "{missing}"
    );
    assert!(hub.take().is_empty());
}

#[test]
fn an_update_keeps_what_the_user_changed() {
    let repo = Arc::new(Mutex::new((String::new(), BTreeMap::new())));
    let hub = hub_at(repo.clone());
    let user = User::new("update", &hub);
    let base = user
        .path("models")
        .join(Checkpoint::ModernBertNli.home_subdir());
    write_all(&base, &nli());
    fine_tune(&user.path("ft"));
    let shipped = tree(&user.path("ft"));
    let dir = user.path("models/hf/org--model");
    let [calibration, manifest, settings] = [
        "lemmata_calibration.json",
        "training_manifest.json",
        "tokenizer_config.json",
    ];
    // A new commit of the repo, downloaded over the old one. Returns the messages.
    let update = |commit: char, edit: &dyn Fn(&mut Files)| -> String {
        let mut files = shipped.clone();
        files.insert(settings.into(), format!("{{\"v\": \"{commit}\"}}").into());
        edit(&mut files);
        *repo.lock().unwrap() = (commit.to_string().repeat(40), files);
        let (code, _, messages) = user.run(&["download", "hf:org/model"]);
        assert_eq!(code, Some(0), "{messages}");
        // The manifest records the SHA-256 of the calibration beside it.
        let (code, out, err) =
            user.lemmata(&["finetune", "verify", "--artifact", dir.to_str().unwrap()]);
        assert_eq!(code, Some(0), "{commit}: {out}{err}");
        messages
    };
    // What `calibrate --persist-to-model` does.
    let calibrate = |temperature: f64| -> Vec<u8> {
        let profile = json!({"checkpoint": "modernbert-nli", "temperature": temperature,
            "temperature_by_options": {}, "loss_function": "nll",
            "metadata": {"dataset": "", "samples_evaluated": 9, "calibrated_at": ""}});
        let profile = serde_json::from_value(profile).unwrap();
        save_checkpoint_calibration_at(&dir, &profile).unwrap();
        tree(&dir)[calibration].clone()
    };

    update('a', &|_| {});
    let mine = calibrate(2.5);
    write(&dir.join(settings), "{\"mine\": true}");

    // The weights are the same, so the temperatures still fit them. The other file does not stay.
    let messages = update('b', &|_| {});
    let now = tree(&dir);
    assert_eq!(now[calibration], mine);
    assert!(messages.contains("lemmata_calibration.json: yours is kept"));
    assert_eq!(now[settings], b"{\"v\": \"b\"}");
    assert_eq!(
        now["tokenizer_config.json.before-update"],
        b"{\"mine\": true}"
    );
    assert!(messages.contains("tokenizer_config.json.before-update"));
    // `calibrate` changed the manifest, not the user.
    assert!(!now.contains_key("training_manifest.json.before-update"));

    // The new version has no calibration of its own.
    update('c', &|files| {
        let mut doc: Value = serde_json::from_slice(&files[manifest]).unwrap();
        doc["artifacts"]["calibration_sha256"] = Value::Null;
        files.insert(manifest.into(), doc.to_string().into());
        files.remove(calibration);
    });
    assert_eq!(tree(&dir)[calibration], mine);

    // New weights: the temperatures do not fit them.
    let new_weights = |files: &mut Files| {
        let weights = safetensors("base_model.model.x.lora_A.weight", &[75_001]);
        let mut doc: Value = serde_json::from_slice(&files[manifest]).unwrap();
        doc["artifacts"]["adapter_safetensors_sha256"] = sha256_hex(&weights).into();
        files.insert(manifest.into(), doc.to_string().into());
        files.insert("adapter_model.safetensors".into(), weights);
    };
    let messages = update('d', &new_weights);
    let now = tree(&dir);
    assert_eq!(now[calibration], shipped[calibration]);
    assert_eq!(now["lemmata_calibration.json.before-update"], mine);
    assert!(messages.contains("lemmata_calibration.json.before-update"));

    // "Delete it to download it again" holds for each of the two files that `calibrate` writes.
    for name in [calibration, manifest] {
        let mine = calibrate(3.5);
        std::fs::remove_file(dir.join(name)).unwrap();
        update('d', &new_weights);
        let want = match name == calibration {
            true => &shipped[calibration],
            false => &mine,
        };
        assert_eq!(&tree(&dir)[calibration], want, "{name}");
    }

    // An update that stopped in the middle left no record. Nothing says which weights the
    // temperatures were fitted on, so they do not stay.
    let mine = calibrate(4.5);
    std::fs::remove_file(dir.join("lemmata_source.json")).unwrap();
    update('d', &new_weights);
    let now = tree(&dir);
    assert_eq!(now[calibration], shipped[calibration]);
    assert_eq!(now["lemmata_calibration.json.before-update-2"], mine);
}

/// The Hugging Face CLI keeps the commit and the hash of each file beside it.
#[test]
fn a_folder_of_the_hf_cli_is_checked_against_its_records() {
    let hub = Server::start(|_| status(500));
    let user = User::new("hf_cli", &hub);
    write_all(&user.path("plain"), &nli());
    let good = sha256_hex(&nli()[WEIGHTS]);
    let import = |config: &str, weights: &str, sha256: &str, args: &[&str]| {
        for (name, commit, etag) in [
            ("config.json", config, "a".repeat(40)),
            (WEIGHTS, weights, sha256.to_string()),
        ] {
            let meta = format!("plain/.cache/huggingface/download/{name}.metadata");
            write(&user.path(&meta), format!("{commit}\n{etag}\n1.5\n"));
        }
        user.models(&[&["import", "plain", "--as", "hf:org/a"], args].concat())
    };
    let damaged = "b".repeat(64);
    for (config, weights, sha256, args, want) in [
        (PUSHED, COMMIT, &good, &[][..], "files of two commits"),
        (PUSHED, PUSHED, &good, &["--revision", COMMIT], PUSHED),
        (COMMIT, COMMIT, &damaged, &[], "is damaged"),
    ] {
        let error = import(config, weights, sha256, args).unwrap_err();
        assert!(error.contains(want), "{want}: {error}");
        let copied = names(&user.path("models"));
        assert!(copied.is_empty(), "{want}: {copied:?}");
    }
    import(COMMIT, COMMIT, &good, &[]).unwrap();
    let record = read_json(&user.path("models/hf/org--a/lemmata_source.json"));
    assert_eq!(record["revision"], COMMIT);
}

/// `download --verify-only` names `models inspect` as its new name, so a CI step relies on the exit
/// code.
#[test]
fn inspect_fails_when_a_file_is_missing() {
    let hub = Server::start(|_| status(500));
    let user = User::new("incomplete", &hub);
    let base = user
        .path("models")
        .join(Checkpoint::ModernBertNli.home_subdir());
    write_all(&base, &nli());
    write_all(&user.path("models/hf/org--model"), &nli());
    write_all(&user.path("dir"), &nli());
    fine_tune(&user.path("ft"));
    let inspect = |model: &str| -> (Option<i32>, Value, String) {
        let (code, out, _) = user.run(&["inspect", model, "--json"]);
        let (text_code, stdout, stderr) = user.run(&["inspect", model]);
        assert_eq!(code, text_code, "{model}");
        (code, serde_json::from_str(&out).unwrap(), stdout + &stderr)
    };
    for model in ["modernbert-nli", "hf:org/model", "dir", "ft"] {
        let (code, json, text) = inspect(model);
        assert_eq!((code, &json["missing_files"]), (Some(0), &json!([])));
        assert!(text.contains("✓ classify"), "{text}");
    }

    for name in ["tokenizer.json", WEIGHTS, "config.json"] {
        for (model, dir) in [
            ("modernbert-nli", &base),
            ("hf:org/model", &user.path("models/hf/org--model")),
            ("dir", &user.path("dir")),
        ] {
            let aside = user.path("aside");
            std::fs::rename(dir.join(name), &aside).unwrap();
            let (code, json, text) = inspect(model);
            assert_eq!(code, Some(1), "{model} without {name}: {text}");
            assert_eq!(json["missing_files"], json!([name]));
            for group in json["commands"].as_array().unwrap() {
                assert_eq!(group["works"], false, "{model} without {name}: {group}");
            }
            assert!(text.contains(&format!("   - {name}\n")), "{text}");
            assert!(!text.contains("✓"), "{text}");
            // The adapter is whole. Only the commands that read its base do not work.
            if model == "modernbert-nli" {
                let (code, json, text) = inspect("ft");
                assert_eq!((code, &json["missing_files"]), (Some(0), &json!([name])));
                assert!(text.contains("✗ classify"), "{text}");
                assert!(text.contains("✗ finetune merge"), "{text}");
                assert!(text.contains("✓ models push"), "{text}");
            }
            std::fs::rename(&aside, dir.join(name)).unwrap();
        }
    }
    std::fs::remove_file(user.path("ft/adapter_model.safetensors")).unwrap();
    let error = user.models(&["inspect", "ft"]).unwrap_err();
    assert!(
        error.contains("Missing adapter_model.safetensors"),
        "{error}"
    );
}

#[test]
fn list_shows_the_recommended_models_without_the_network() {
    let hub = Server::start(|_| status(500));
    let user = User::new("list", &hub);
    let list = user.json(&["list"]);
    assert!(list["device"].as_str().is_some_and(|s| !s.is_empty()));
    let models = list["models"].as_array().unwrap();
    assert_eq!(models.len(), 14);
    for model in models {
        for key in ["model", "repo_id", "parameters", "license", "runs_in"] {
            assert!(model[key].is_string(), "{key}: {model}");
        }
        assert!(model["weights_bytes"].is_u64() && model["context_window"].is_u64());
        assert_eq!(model["installed"], false);
    }
    let text = user.models(&[]).unwrap();
    assert!(text.contains("hf:answerdotai/ModernBERT-base"), "{text}");
    assert!(hub.take().is_empty());
}

// --- info, search, and download ----------------------------------------------------------------

#[test]
fn info_says_whether_lemmata_runs_a_model_and_fetches_no_weights() {
    let hub = hub_of(nli());
    let user = User::new("info", &hub);
    let info = user.json(&["info", "-c", "org/model"]);
    assert_eq!(info["commit"], COMMIT);
    assert_eq!(info["license"], "mit");
    assert_eq!(info["runs_in_lemmata"], true);
    let read = [
        "config.json",
        WEIGHTS,
        "tokenizer.json",
        "tokenizer_config.json",
    ];
    let size: usize = read.iter().map(|name| nli()[name].len()).sum();
    assert_eq!(info["download_bytes"], size);
    assert_eq!(info["files"].as_array().unwrap().len(), nli().len());
    assert_eq!(info["installed"]["installed"], false);
    assert!(!hub.take().iter().any(|r| r.what.ends_with(WEIGHTS)));

    let mut llama = nli();
    llama.insert("config.json", b"{\"model_type\": \"llama\"}".to_vec());
    let hub = hub_of(llama);
    let user = User::new("info", &hub);
    let info = user.json(&["info", "hf:org/model"]);
    assert_eq!(info["runs_in_lemmata"], false);
    assert!(
        info["why_not"].as_str().unwrap().contains("llama"),
        "{info}"
    );
    let text = user.models(&["info", "hf:org/model"]).unwrap();
    assert!(text.contains("no: lemmata cannot run this model"), "{text}");
}

#[test]
fn search_merges_the_tags_and_lists_each_model_once() {
    let hub = Server::start(|r| {
        let hit = |id: &str, n: u64| json!({"id": id, "downloads": n, "likes": 1, "tags": []});
        ok(match r.query.rsplit_once("filter=").unwrap().1 {
            "decision-model" => json!([hit("org/small", 5), hit("org/both", 90)]),
            "text-classification" => json!([hit("org/both", 90), hit("org/large", 700)]),
            _ => json!([]),
        })
    });
    let user = User::new("search", &hub);
    let found = |args: &[&str]| -> Vec<String> {
        let hits = user.json(&[&["search", "refund"], args].concat());
        let hits = hits.as_array().unwrap().iter();
        hits.map(|h| h["repo_id"].as_str().unwrap().into())
            .collect()
    };
    assert_eq!(found(&[]), ["org/large", "org/both", "org/small"]);
    assert_eq!(hub.take().len(), 4);
    assert_eq!(found(&["--limit", "2"]), ["org/large", "org/both"]);
    hub.take();
    // The user's tags must all match, so they are one search.
    assert_eq!(found(&["--tag", "de", "--tag", "decision-model"]).len(), 2);
    let asked = hub.take();
    assert_eq!(asked.len(), 1);
    assert!(asked[0].query.contains("search=refund"), "{asked:?}");
    assert!(
        asked[0].query.contains("filter=de&filter=decision-model"),
        "{asked:?}"
    );
}

#[test]
fn download_plans_first_and_keeps_two_models_apart() {
    let hub = hub_of(nli());
    let user = User::new("download", &hub);
    let home = user.path("models/hf/org--model");
    let plan = user.json(&["download", "hf:org/model", "--dry-run"]);
    assert_eq!(plan["dry_run"], true);
    assert_eq!(plan["models"][0]["path"], home.to_str().unwrap());
    assert_eq!(plan["models"][0]["files"].as_array().unwrap().len(), 4);
    assert!(!home.exists());
    assert!(!hub.take().iter().any(|r| r.what.ends_with(WEIGHTS)));

    let done = user.json(&["download", "-c", "hf:org/model"]);
    assert_eq!(done["models"][0]["revision"], COMMIT);
    assert_eq!(tree(&home)[WEIGHTS], nli()[WEIGHTS]);
    let text = user.models(&["download", "org/model"]).unwrap();
    assert!(text.contains("Use it with `-c hf:org/model`"), "{text}");

    // A folder of a repo, in Laya's layout.
    let mut laya = nli();
    for (from, to) in [
        ("config.json", "m/encoder/config.json"),
        ("tokenizer.json", "m/tokenizer/tokenizer.json"),
        (WEIGHTS, "m/model.safetensors"),
    ] {
        let body = laya.remove(from).unwrap();
        laya.insert(to, body);
    }
    laya.insert("m/rl_agent_config.json", b"{}".to_vec());
    let user_of_laya = User::new("folder-of-a-repo", &hub_of(laya));
    let download = ["download", "org/model", "--subfolder", "m"];
    let text = user_of_laya.models(&download).unwrap();
    let dir = user_of_laya.path("models/hf/org--model/m");
    let use_it = format!("Use it with `-c {}`", dir.display());
    assert!(text.contains(&use_it), "{text}");

    // One directory holds one model, and lemmata reads no shards.
    let mut other = nli();
    let body = other.remove(WEIGHTS).unwrap();
    let index = json!({"weight_map": {"x": "a.safetensors"}}).to_string();
    other.insert("a.safetensors", body);
    other.insert("model.safetensors.index.json", index.into_bytes());
    let sharded = User::new("sharded", &hub_of(other));
    let error = sharded.models(&["download", "hf:org/model"]).unwrap_err();
    assert!(error.contains("shard"), "{error}");
    sharded
        .models(&["download", "hf:org/model", "--raw"])
        .unwrap();
    let dir = home.to_str().unwrap();
    let error = user.models(&["download", "english", "--dry-run", "-t", dir]);
    assert!(error.is_err(), "{error:?}");
}

/// Each model type of the BERT family, as an NLI model and as a base encoder.
#[test]
fn the_bert_family_downloads_and_shows_the_commands_that_run_it() {
    for (model_type, class, output, positions) in [
        ("bert", "Bert", "classifier", 512),
        ("roberta", "Roberta", "classifier.out_proj", 514),
        ("xlm-roberta", "XLMRoberta", "classifier.out_proj", 514),
        ("electra", "Electra", "classifier.out_proj", 512),
        ("distilbert", "DistilBert", "classifier", 512),
    ] {
        for (head, weight, works) in [
            (
                "ForSequenceClassification",
                output,
                [true, true, false, false],
            ),
            (
                "Model",
                "embeddings.word_embeddings",
                [false, true, false, false],
            ),
        ] {
            let (class, weight) = (format!("{class}{head}"), format!("{weight}.weight"));
            let hub = hub_of(encoder(model_type, positions, &class, &weight));
            let user = User::new(&class, &hub);
            let info = user.json(&["info", "hf:org/model"]);
            assert_eq!(info["runs_in_lemmata"], true, "{class}: {info}");
            assert_eq!(info["needs_fine_tuning"], head == "Model", "{class}");
            let text = user.models(&["download", "hf:org/model"]).unwrap();
            let ready = format!("({model_type}). Use it with `-c hf:org/model`");
            assert!(text.contains(&ready), "{text}");
            let model = user.json(&["inspect", "hf:org/model"]);
            assert_eq!(model["family"], model_type);
            // RoBERTa's table has two rows that no token uses.
            assert_eq!(model["max_length_limit"], 512, "{class}");
            let commands = model["commands"].as_array().unwrap().iter();
            let runs: Vec<_> = commands.map(|c| c["works"].as_bool().unwrap()).collect();
            assert_eq!(runs, works, "{class}: {model}");
            let list = user.json(&["list"]);
            let mut models = list["models"].as_array().unwrap().iter();
            let listed = models.find(|m| m["model"] == "hf:org/model").unwrap();
            let runs_in = match head == "Model" {
                true => "lemmata, once fine-tuned",
                false => "lemmata",
            };
            assert_eq!(listed["runs_in"], runs_in, "{class}");
        }
    }

    // A sentiment model has no answer to an NLI question, but its encoder can learn one.
    let class = "BertForSequenceClassification";
    let mut sentiment = encoder("bert", 512, class, "classifier.weight");
    let config = String::from_utf8(sentiment["config.json"].clone()).unwrap();
    let config = config.replace("entailment", "joy");
    sentiment.insert("config.json", config.into_bytes());
    let user = User::new("sentiment", &hub_of(sentiment));
    let text = user.models(&["info", "hf:org/model"]).unwrap();
    assert!(text.contains("finetune run --direct-head"), "{text}");
}

/// Only the Python code of its authors runs this model, so it comes whole, also when another trainer
/// than train.py trains it. Every command that names it says which flag it needs.
#[test]
fn a_model_with_code_of_its_own_comes_whole_and_names_the_flag() {
    let config = json!({"architectures": ["NemotronForDecision"], "model_type": "ministral3",
        "dtype": "bfloat16",
        "auto_map": {"AutoModel": "modeling_nemotron_decision.NemotronForDecision"}});
    let index = json!({"metadata": {"total_size": 17_000_000_000u64},
        "weight_map": {"x": "a.safetensors"}});
    let files = BTreeMap::from([
        ("config.json", config.to_string().into_bytes()),
        (
            "model.safetensors.index.json",
            index.to_string().into_bytes(),
        ),
        ("a.safetensors", safetensors("x", &[2, 8])),
        (
            "modeling_nemotron_decision.py",
            b"raise SystemExit".to_vec(),
        ),
    ]);
    let user = User::new("own-code", &hub_of(files.clone()));
    let text = user.models(&["info", "hf:org/model"]).unwrap();
    assert!(text.contains("with --trust-remote-code"), "{text}");
    let info = user.json(&["info", "hf:org/model"]);
    assert_eq!(info["needs_trust_remote_code"], true, "{info}");

    let text = user.models(&["download", "hf:org/model"]).unwrap();
    assert!(
        text.contains("`-c hf:org/model --trust-remote-code`"),
        "{text}"
    );
    let mut want: Vec<&str> = files.keys().copied().collect();
    want.push("lemmata_source.json");
    want.sort_unstable();
    let dir = user.path("models/hf/org--model");
    assert_eq!(names(&dir), want);

    let runs_in = || {
        let list = user.json(&["list"]);
        let mut models = list["models"].as_array().unwrap().iter();
        let model = models.find(|m| m["model"] == "hf:org/model").unwrap();
        model["runs_in"].clone()
    };
    assert_eq!(runs_in(), "lemmata, with --trust-remote-code");
    let model = user.json(&["inspect", "hf:org/model"]);
    let takes = &model["commands"][0];
    let commands = json!(["classify", "eval", "defer", "conformal"]);
    assert_eq!(
        (&takes["commands"], &takes["works"]),
        (&commands, &json!(true))
    );
    assert!(
        takes["note"]
            .as_str()
            .unwrap()
            .contains("--trust-remote-code")
    );

    // The download recorded which files the model has, so one that is gone is noticed.
    std::fs::remove_file(dir.join("a.safetensors")).unwrap();
    // The record of someone else's folder can hold any name. `run` finds an escape character.
    let mut record = read_json(&dir.join("lemmata_source.json"));
    record["files"]["b\u{1b}[2J.json"] = json!("0");
    write(&dir.join("lemmata_source.json"), record.to_string());
    let error = user.models(&["inspect", "hf:org/model"]).unwrap_err();
    let missing = "lemmata needs a.safetensors, b.json";
    assert!(error.contains(missing), "{error}");
    assert_eq!(runs_in(), Value::Null);
}

/// A GPU host downloads the weights of a base that is too large for train.py, so they stay there.
#[test]
fn download_leaves_the_weights_of_a_base_for_another_trainer() {
    let config = json!({"model_type": "qwen3_5", "dtype": "bfloat16",
        "architectures": ["Qwen3_5ForConditionalGeneration"]});
    let index = json!({"metadata": {"total_size": 10_400_000_000u64},
        "weight_map": {"x": "a.safetensors"}});
    let files = BTreeMap::from([
        ("config.json", config.to_string().into_bytes()),
        ("tokenizer.json", b"{}".to_vec()),
        ("chat_template.jinja", b"x".to_vec()),
        ("new256-profile.json", b"{}".to_vec()),
        (
            "model.safetensors.index.json",
            index.to_string().into_bytes(),
        ),
        ("a.safetensors", safetensors("x", &[2, 8])),
        ("modeling.py", b"raise SystemExit".to_vec()),
    ]);
    let hub = hub_of(files.clone());
    let user = User::new("large-base", &hub);
    let text = user.models(&["download", "hf:org/model"]).unwrap();
    assert!(
        text.contains("`lemmata finetune run -c hf:org/model`, which trains it with Axolotl"),
        "{text}"
    );
    let dir = user.path("models/hf/org--model");
    let mut want: Vec<&str> = files.keys().copied().collect();
    want.retain(|name| !["a.safetensors", "modeling.py"].contains(name));
    want.push("lemmata_source.json");
    want.sort_unstable();
    assert_eq!(names(&dir), want);
    assert_eq!(
        read_json(&dir.join("lemmata_source.json"))["revision"],
        COMMIT
    );
    assert!(!hub.take().iter().any(|r| r.what.ends_with("a.safetensors")));
    // It is whole for the one command that takes it.
    let text = user.models(&["inspect", "hf:org/model"]).unwrap();
    assert!(
        text.contains("✓ finetune run\n     Axolotl trains it on a GPU host"),
        "{text}"
    );
}
