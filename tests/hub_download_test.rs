//! The Hugging Face Hub client against a mock server on 127.0.0.1: what it requests, what it
//! refuses, and what it leaves on disk.

use lemmata::engine::dataset::sha256_hex;
use lemmata::model::HfRepo;
use lemmata::model::downloader::{refuse_other_model, refuse_shards};
use lemmata::model::hub::{Hub, Plan, SourceRecord};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const TOKEN: &str = "hf_neverShowThisToken";
const WEIGHTS: &str = "model.safetensors";

// --- the mock server ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Request {
    path: String,
    headers: BTreeMap<String, String>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name).map(String::as_str)
    }
}

struct Reply {
    status: u16,
    headers: Vec<(&'static str, String)>,
    body: Vec<u8>,
    /// Close the connection after this many bytes of the body.
    cut: Option<usize>,
}

fn reply(status: u16, body: impl Into<Vec<u8>>) -> Reply {
    Reply {
        status,
        headers: Vec::new(),
        body: body.into(),
        cut: None,
    }
}

fn redirect(to: String) -> Reply {
    let mut r = reply(302, "");
    r.headers.push(("Location", to));
    r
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
            for stream in listener.incoming().flatten() {
                let (answer, seen) = (answer.clone(), seen.clone());
                std::thread::spawn(move || {
                    let request = read_request(&stream);
                    seen.lock().unwrap().push(request.clone());
                    write_reply(stream, &answer(&request));
                });
            }
        });
        Self { url, log }
    }

    fn requests(&self) -> Vec<Request> {
        self.log.lock().unwrap().clone()
    }

    /// How many requests named a path that ends in `suffix`.
    fn count(&self, suffix: &str) -> usize {
        let log = self.log.lock().unwrap();
        log.iter().filter(|r| r.path.ends_with(suffix)).count()
    }
}

fn read_request(stream: &TcpStream) -> Request {
    let mut lines = BufReader::new(stream).lines().map_while(Result::ok);
    let first = lines.next().unwrap_or_default();
    let headers = lines
        .take_while(|line| !line.is_empty())
        .filter_map(|line| {
            let (name, value) = line.split_once(':')?;
            Some((name.to_ascii_lowercase(), value.trim().to_string()))
        })
        .collect();
    Request {
        path: first.split(' ').nth(1).unwrap_or_default().to_string(),
        headers,
    }
}

fn write_reply(mut stream: TcpStream, reply: &Reply) {
    let mut head = format!(
        "HTTP/1.1 {} X\r\nContent-Length: {}\r\nConnection: close\r\n",
        reply.status,
        reply.body.len()
    );
    for (name, value) in &reply.headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    let sent = reply.cut.unwrap_or(reply.body.len());
    // The client may hang up first, when it refuses the answer.
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(b"\r\n");
    let _ = stream.write_all(&reply.body[..sent]);
}

// --- a repo on it ------------------------------------------------------------------------------

type Files = BTreeMap<String, Vec<u8>>;

fn files(entries: &[(&str, &[u8])]) -> Files {
    entries
        .iter()
        .map(|(name, body)| (name.to_string(), body.to_vec()))
        .collect()
}

/// Weights, and big enough that a cut or a resume falls inside them.
fn blob(seed: u8) -> Vec<u8> {
    (0..300_000u32)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8 ^ seed)
        .collect()
}

/// A safetensors file with one byte, for a command that reads the header.
fn tensor(value: u8) -> Vec<u8> {
    let header = br#"{"x": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}}"#;
    let length = (header.len() as u64).to_le_bytes();
    [&length[..], &header[..], &[value]].concat()
}

/// The API's answer for `files`: sizes for all, and a SHA-256 for weights and tokenizer.json.
fn listing(files: &Files, commit: &str) -> Value {
    let siblings: Vec<Value> = files
        .iter()
        .map(|(name, body)| {
            let mut s = json!({"rfilename": name, "size": body.len(), "blobId": "0"});
            if name.ends_with(".safetensors") || name.ends_with("tokenizer.json") {
                s["lfs"] = json!({"sha256": sha256_hex(body), "size": body.len()});
            }
            s
        })
        .collect();
    json!({"id": "org/model", "sha": commit, "siblings": siblings})
}

/// Sends `body`, or the part of it that a `Range` header asks for.
fn ranged(request: &Request, body: &[u8]) -> Reply {
    let from = request
        .header("range")
        .and_then(|r| r.strip_prefix("bytes=")?.strip_suffix('-')?.parse().ok());
    let Some(from) = from else {
        return reply(200, body);
    };
    let from: usize = from;
    let mut r = reply(206, &body[from..]);
    let range = format!("bytes {from}-{}/{}", body.len() - 1, body.len());
    r.headers.push(("Content-Range", range));
    r
}

fn answer(files: &Files, request: &Request) -> Reply {
    if request.path.starts_with("/api/models/org/model/revision/") {
        return reply(200, listing(files, COMMIT).to_string());
    }
    let name = request
        .path
        .strip_prefix(&format!("/org/model/resolve/{COMMIT}/"))
        .unwrap_or_default();
    match files.get(name) {
        Some(body) => ranged(request, body),
        None => reply(404, "no such file"),
    }
}

fn modernbert() -> Vec<u8> {
    json!({"model_type": "modernbert", "architectures": ["ModernBertForSequenceClassification"],
           "hidden_size": 8, "vocab_size": 100, "id2label": {"0": "entailment", "1": "other"}})
    .to_string()
    .into_bytes()
}

/// A repo that lemmata runs, in the plain Hugging Face layout.
fn plain_repo() -> Files {
    files(&[
        ("config.json", &modernbert()),
        ("tokenizer.json", b"{\"tokenizer\": true}"),
        ("tokenizer_config.json", b"{}"),
        (WEIGHTS, &blob(1)),
    ])
}

fn hub_with(server: &Server, vars: &[(&str, &Path)]) -> Hub {
    let mut env: BTreeMap<String, OsString> = vars
        .iter()
        .map(|(name, value)| (name.to_string(), value.as_os_str().to_owned()))
        .collect();
    env.insert("HF_ENDPOINT".into(), server.url.clone().into());
    Hub::from_env_with(|name| env.get(name).cloned()).unwrap()
}

fn hub(server: &Server) -> Hub {
    hub_with(server, &[])
}

fn repo() -> HfRepo {
    HfRepo::parse("hf:org/model").unwrap().unwrap()
}

fn names(plan: &Plan) -> Vec<&str> {
    plan.files.iter().map(|f| f.name.as_str()).collect()
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("lemmata_hub_{tag}_{}_{nanos}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Every file below `dir`, except the lock.
fn tree(dir: &Path) -> Files {
    let mut found = Files::new();
    let mut todo = vec![dir.to_path_buf()];
    while let Some(next) = todo.pop() {
        for entry in std::fs::read_dir(next).unwrap().flatten() {
            let path = entry.path();
            if entry.file_type().unwrap().is_dir() {
                todo.push(path);
            } else if entry.file_name() != ".lemmata.lock" {
                let name = path.strip_prefix(dir).unwrap().to_string_lossy().into();
                found.insert(name, std::fs::read(&path).unwrap());
            }
        }
    }
    found
}

// --- what is selected --------------------------------------------------------------------------

#[test]
fn a_subfolder_checkpoint_is_stored_without_its_prefix_code_or_pictures() {
    let laya = files(&[
        ("multilingual/rl_agent_config.json", b"{\"max_len\": 512}"),
        (
            "multilingual/encoder/config.json",
            b"{\"vocab_size\": 256000}",
        ),
        ("multilingual/tokenizer/tokenizer.json", b"{}"),
        ("multilingual/tokenizer/tokenizer_config.json", b"{}"),
        ("multilingual/model.safetensors", &blob(2)),
        ("multilingual/eval/results.json", b"{}"),
        ("multilingual/assets/config.json", b"{}"),
        ("multilingual/rl_agent_api.py", b"import os"),
        ("multilingual/pytorch_model.bin", b"pickle"),
        ("multilingual/plot.png", b"png"),
        ("model.safetensors", &blob(3)),
        ("rl_agent_config.json", b"{}"),
    ]);
    let served = laya.clone();
    let server = Server::start(move |r| answer(&served, r));
    let hub = hub(&server);
    let plan = hub.plan(&repo(), "main", "multilingual/", false).unwrap();
    let wanted = [
        "encoder/config.json",
        "model.safetensors",
        "rl_agent_config.json",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
    ];
    assert_eq!(names(&plan), wanted);
    assert_eq!(plan.commit, COMMIT);
    assert_eq!(server.count(".safetensors"), 0, "a plan fetches no weights");

    let dir = temp_dir("subfolder");
    let source = hub.download(&plan, &dir).unwrap();
    let mut on_disk = tree(&dir);
    let record: Value =
        serde_json::from_slice(&on_disk.remove(SourceRecord::FILE).unwrap()).unwrap();
    assert_eq!(on_disk.keys().collect::<Vec<_>>(), wanted);
    for (name, body) in &on_disk {
        assert_eq!(body, &laya[&format!("multilingual/{name}")], "{name}");
        assert_eq!(record["files"][name], sha256_hex(body), "{name}");
    }
    assert_eq!(record["schema_version"], 1);
    assert_eq!(record["repo_id"], "org/model");
    assert_eq!(record["subfolder"], "multilingual");
    assert_eq!(record["revision"], COMMIT);
    assert_eq!(SourceRecord::load(&dir), Some(source.clone()));

    // A complete directory needs no request at all.
    let before = server.requests().len();
    assert_eq!(hub.download(&plan, &dir).unwrap(), source);
    assert_eq!(server.requests().len(), before);

    let missing = hub.plan(&repo(), "main", "nope", false).unwrap_err();
    assert!(
        missing.to_string().contains("no files in 'nope'"),
        "{missing}"
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn shards_come_from_the_index_at_the_root_and_in_a_subfolder() {
    let index = |a: &str, b: &str| {
        json!({"weight_map": {"x.weight": a, "y.weight": b, "z.weight": a}})
            .to_string()
            .into_bytes()
    };
    let mut plain = plain_repo();
    plain.remove(WEIGHTS);
    plain.extend(files(&[
        (
            "model.safetensors.index.json",
            &index("s-1.safetensors", "s-2.safetensors"),
        ),
        ("s-1.safetensors", &blob(4)),
        ("s-2.safetensors", &blob(5)),
        ("s-3.safetensors", &blob(6)),
    ]));
    let server = Server::start(move |r| answer(&plain, r));
    let plan = hub(&server).plan(&repo(), "main", "", false).unwrap();
    assert_eq!(
        names(&plan),
        [
            "config.json",
            "model.safetensors.index.json",
            "s-1.safetensors",
            "s-2.safetensors",
            "tokenizer.json",
            "tokenizer_config.json"
        ]
    );
    let refused = refuse_shards(&plan).unwrap_err().to_string();
    assert!(refused.contains("--raw"), "{refused}");

    // A composite decision model names its files in config.json, and its index is in `backbone/`.
    let config = json!({
        "decision_format": "vllm-sr-decision", "model_type": "decision2",
        "backbone": {"config": "backbone/config.json", "index": "backbone/model.safetensors.index.json",
                     "weights": ["backbone/m-1.safetensors"], "name": "qwen3.5"},
        "decision_weights": {"decision_head": "heads/decision_head.safetensors"},
        "tokenizer": {"json": "native/tokenizer.json"},
        "calibration": {"temperature_file": "native/temperature.json"},
        "manifest": "MODEL_MANIFEST.json",
    });
    let composite = files(&[
        ("config.json", config.to_string().as_bytes()),
        ("MODEL_MANIFEST.json", b"{}"),
        ("backbone/config.json", b"{}"),
        (
            "backbone/model.safetensors.index.json",
            &index("m-1.safetensors", "m-2.safetensors"),
        ),
        ("backbone/m-1.safetensors", &blob(7)),
        ("backbone/m-2.safetensors", &blob(8)),
        ("heads/decision_head.safetensors", &blob(9)),
        ("native/tokenizer.json", b"{}"),
        ("native/temperature.json", b"{}"),
        ("native/unnamed.json", b"{}"),
        ("readout.safetensors", &blob(10)),
        ("modeling_decision2.py", b"import os"),
        // Pushed from a directory that lemmata had downloaded.
        ("lemmata_source.json", b"{}"),
    ]);
    let served = composite.clone();
    let server = Server::start(move |r| answer(&served, r));
    let hub = hub(&server);
    let refused = hub
        .plan(&repo(), "main", "", false)
        .unwrap_err()
        .to_string();
    assert!(
        refused.contains("decision2") && refused.contains("--raw"),
        "{refused}"
    );
    let plan = hub.plan(&repo(), "main", "", true).unwrap();
    let mut wanted: Vec<&str> = composite.keys().map(String::as_str).collect();
    let skipped = [
        "modeling_decision2.py",
        "native/unnamed.json",
        SourceRecord::FILE,
    ];
    wanted.retain(|n| !skipped.contains(n));
    assert_eq!(names(&plan), wanted);
    let dir = temp_dir("composite");
    hub.download(&plan, &dir).unwrap();
    assert_eq!(tree(&dir)["backbone/m-2.safetensors"], blob(8));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_model_that_a_worker_runs_comes_with_its_whole_repository() {
    let config =
        json!({"auto_map": {"AutoModel": "modeling_nemotron_decision.NemotronForDecision"}});
    let shard = "model.safetensors-00001-of-00001.safetensors";
    let index = json!({"weight_map": {"w": shard}}).to_string();
    let nemotron = files(&[
        ("LICENSE", b"OpenMDW-1.1"),
        ("assets/banner.png", b"png"),
        ("config.json", config.to_string().as_bytes()),
        ("modeling_nemotron_decision.py", b"import torch"),
        (shard, &blob(13)),
        ("model.safetensors.index.json", index.as_bytes()),
        // Pushed from a directory that lemmata had downloaded.
        ("lemmata_source.json", b"{}"),
    ]);
    let served = nemotron.clone();
    let server = Server::start(move |r| answer(&served, r));
    let hub = hub(&server);
    let plan = hub.plan(&repo(), "main", "", false).unwrap();
    let mut wanted: Vec<&str> = nemotron.keys().map(String::as_str).collect();
    wanted.retain(|n| *n != SourceRecord::FILE);
    assert_eq!(names(&plan), wanted);
    refuse_shards(&plan).unwrap();

    let dir = temp_dir("worker");
    let record = hub.download(&plan, &dir).unwrap();
    assert_eq!(
        record.files["modeling_nemotron_decision.py"],
        sha256_hex(b"import torch")
    );
    let text = repo().ready(&dir).unwrap();
    assert!(text.contains("--trust-remote-code"), "{text}");
    // The Hugging Face CLI leaves no record.
    std::fs::remove_file(dir.join(SourceRecord::FILE)).unwrap();
    let e = repo().verify_download(&dir).unwrap_err().to_string();
    assert!(e.contains("lemmata models download hf:org/model"), "{e}");
    std::fs::remove_dir_all(dir).unwrap();

    // vega-U reads its input with this model. It has no code, but no native loader either.
    let qwen = files(&[
        ("config.json", b"{\"model_type\": \"qwen3_5\"}"),
        (shard, &blob(14)),
        ("model.safetensors.index.json", index.as_bytes()),
        ("vocab.json", b"{}"),
    ]);
    let wanted: Vec<String> = qwen.keys().cloned().collect();
    let server = Server::start(move |r| {
        let mut request = r.clone();
        request.path = r.path.replace("Qwen/Qwen3.5-0.8B", "org/model");
        answer(&qwen, &request)
    });
    let reader = HfRepo::parse(lemmata::model::worker::VEGA_READER);
    let plan = self::hub(&server)
        .plan(&reader.unwrap().unwrap(), "main", "", false)
        .unwrap();
    assert_eq!(names(&plan), wanted);
    refuse_shards(&plan).unwrap();
}

#[test]
fn adapters_and_direct_heads_need_their_own_weights() {
    let adapter = files(&[
        (
            "adapter_config.json",
            b"{\"peft_type\": \"LORA\", \"r\": 8, \"lora_alpha\": 16}",
        ),
        ("adapter_model.safetensors", &blob(11)),
        (
            "lemmata_head_config.json",
            b"{\"paradigm\": \"direct_classifier\"}",
        ),
        ("direct_head.safetensors", &blob(12)),
        ("lemmata_calibration.json", b"{}"),
        ("training_args.bin", b"pickle"),
    ]);
    let served = adapter.clone();
    let server = Server::start(move |r| answer(&served, r));
    let plan = hub(&server).plan(&repo(), "main", "", false).unwrap();
    assert_eq!(
        names(&plan),
        [
            "adapter_config.json",
            "adapter_model.safetensors",
            "direct_head.safetensors",
            "lemmata_calibration.json",
            "lemmata_head_config.json"
        ]
    );

    for (gone, says) in [
        ("direct_head.safetensors", "no direct_head.safetensors"),
        ("adapter_model.safetensors", "no safetensors weights"),
    ] {
        let mut part = adapter.clone();
        part.remove(gone);
        let server = Server::start(move |r| answer(&part, r));
        let error = hub(&server).plan(&repo(), "main", "", false).unwrap_err();
        assert!(error.to_string().contains(says), "{error}");
    }
}

#[test]
fn an_unsupported_model_is_refused_before_any_weight_request() {
    let mut xlnet = plain_repo();
    xlnet.insert(
        "config.json".into(),
        b"{\"model_type\": \"xl\\u001b[2Jnet\"}".to_vec(),
    );
    let mut pickles = plain_repo();
    pickles.remove(WEIGHTS);
    pickles.insert("pytorch_model.bin".into(), blob(1));
    let mut slow_tokenizer = plain_repo();
    slow_tokenizer.remove("tokenizer.json");
    let mut in_folders = plain_repo();
    in_folders.remove(WEIGHTS);
    in_folders.insert(format!("small/{WEIGHTS}"), blob(1));
    in_folders.insert(format!("large/{WEIGHTS}"), blob(2));
    for (repo_files, says) in [
        (
            in_folders,
            "in these folders: large, small. Name one with `lemmata models download --subfolder <folder>`",
        ),
        (xlnet, "model_type 'xlnet'"),
        (pickles, "no safetensors weights"),
        (slow_tokenizer, "no tokenizer.json"),
    ] {
        let server = Server::start(move |r| answer(&repo_files, r));
        let error = hub(&server).plan(&repo(), "main", "", false).unwrap_err();
        let error = format!("{error:#}");
        assert!(
            error.contains(says) && error.contains("hf:org/model"),
            "{error}"
        );
        assert!(!error.contains(|c: char| c.is_control()), "{error:?}");
        assert_eq!(server.count("config.json"), 1);
        assert_eq!(server.count(".safetensors") + server.count(".bin"), 0);
        // The raw mode takes it as it is.
        assert!(hub(&server).plan(&repo(), "main", "", true).is_ok());
    }
}

// --- resume, retry, verify ---------------------------------------------------------------------

/// Serves `plain_repo`, with `weights` answering for the weights. It gets the number of the weight
/// request, from 0.
fn weights_server(
    weights: impl Fn(&Request, usize, &[u8]) -> Reply + Send + Sync + 'static,
) -> Server {
    let (repo_files, body, seen) = (plain_repo(), blob(1), AtomicUsize::new(0));
    Server::start(move |r| match r.path.ends_with(WEIGHTS) {
        true => weights(r, seen.fetch_add(1, Ordering::SeqCst), &body),
        false => answer(&repo_files, r),
    })
}

fn weight_ranges(server: &Server) -> Vec<Option<String>> {
    let requests = server.requests().into_iter();
    requests
        .filter(|r| r.path.ends_with(WEIGHTS))
        .map(|r| r.header("range").map(str::to_string))
        .collect()
}

#[test]
fn a_partial_file_is_resumed_only_when_the_server_continues_it() {
    let some = |s: &str| Some(s.to_string());
    let honest = |r: &Request, _: usize, body: &[u8]| ranged(r, body);
    let ignores_range = |_: &Request, _: usize, body: &[u8]| reply(200, body);
    // Says 206, but sends the file from its start, once.
    let wrong_range = |r: &Request, n: usize, body: &[u8]| {
        let mut whole = reply(206, body);
        let range = format!("bytes 0-{}/{}", body.len() - 1, body.len());
        whole.headers.push(("Content-Range", range));
        if n == 0 { whole } else { ranged(r, body) }
    };
    let not_satisfiable = |r: &Request, n: usize, body: &[u8]| {
        if n == 0 {
            reply(416, "")
        } else {
            ranged(r, body)
        }
    };
    let prefix = blob(1)[..1000].to_vec();
    let resumed = some("bytes=1000-");
    for (tag, server, part, ranges) in [
        (
            "honest",
            weights_server(honest),
            prefix.clone(),
            vec![resumed.clone()],
        ),
        (
            "ignores",
            weights_server(ignores_range),
            prefix.clone(),
            vec![resumed.clone()],
        ),
        (
            "wrong",
            weights_server(wrong_range),
            prefix.clone(),
            vec![resumed.clone(), None],
        ),
        (
            "416",
            weights_server(not_satisfiable),
            prefix.clone(),
            vec![resumed.clone(), None],
        ),
        // The start of another version: only the SHA-256 shows it, so the file is fetched again.
        (
            "stale",
            weights_server(honest),
            vec![7; 1000],
            vec![resumed, None],
        ),
        (
            "too long",
            weights_server(honest),
            vec![7; 400_000],
            vec![None],
        ),
        ("complete", weights_server(honest), blob(1), vec![]),
    ] {
        let hub = hub(&server);
        let plan = hub.plan(&repo(), "main", "", false).unwrap();
        let dir = temp_dir("resume");
        std::fs::write(dir.join("model.safetensors.part"), part).unwrap();
        hub.download(&plan, &dir).unwrap();
        assert_eq!(weight_ranges(&server), ranges, "{tag}");
        let on_disk = tree(&dir);
        assert_eq!(on_disk[WEIGHTS], blob(1), "{tag}");
        assert!(!on_disk.keys().any(|n| n.ends_with(".part")), "{tag}");
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn a_cut_connection_and_a_server_error_are_retried_from_where_they_stopped() {
    let server = weights_server(|r, n, body| {
        let mut full = ranged(r, body);
        match n {
            0 => full.cut = Some(100_000),
            1 => return reply(503, "busy"),
            _ => {}
        }
        full
    });
    let hub = hub(&server);
    let plan = hub.plan(&repo(), "main", "", false).unwrap();
    let dir = temp_dir("cut");
    hub.download(&plan, &dir).unwrap();
    assert_eq!(tree(&dir)[WEIGHTS], blob(1));
    let ranges = weight_ranges(&server);
    assert_eq!(ranges.len(), 3);
    assert_eq!(ranges[0], None);
    assert!(ranges[2].is_some(), "the retry continues the partial file");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_server_that_always_cuts_is_given_up_on_and_the_partial_file_stays() {
    let server = weights_server(|r, _, body| {
        let mut nothing = ranged(r, body);
        nothing.cut = Some(if r.header("range").is_none() { 5000 } else { 0 });
        nothing
    });
    let hub = hub(&server);
    let plan = hub.plan(&repo(), "main", "", false).unwrap();
    let dir = temp_dir("always_cut");
    let error = format!("{:#}", hub.download(&plan, &dir).unwrap_err());
    assert!(
        error.contains("5 attempts") && error.contains(WEIGHTS),
        "{error}"
    );
    assert_eq!(weight_ranges(&server).len(), 5);
    let on_disk = tree(&dir);
    assert_eq!(on_disk["model.safetensors.part"], blob(1)[..5000]);
    assert!(!on_disk.contains_key(WEIGHTS) && !on_disk.contains_key(SourceRecord::FILE));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_body_that_fails_its_check_is_deleted_and_leaves_no_record() {
    let corrupt = |_: &Request, _: usize, body: &[u8]| {
        let mut bad = body.to_vec();
        bad[200_000] ^= 1;
        reply(200, bad)
    };
    let longer = |_: &Request, _: usize, body: &[u8]| reply(200, [body, b"more"].concat());
    for (server, says) in [
        (weights_server(corrupt), "does not match the SHA-256"),
        (weights_server(longer), "more than the 300000 bytes"),
    ] {
        let hub = hub(&server);
        let plan = hub.plan(&repo(), "main", "", false).unwrap();
        let dir = temp_dir("corrupt");
        let error = format!("{:#}", hub.download(&plan, &dir).unwrap_err());
        assert!(error.contains(says) && error.contains("deleted"), "{error}");
        assert_eq!(
            weight_ranges(&server).len(),
            1,
            "a wrong file is not retried"
        );
        // No file is in place, and no record says that the model is complete.
        assert_eq!(tree(&dir).keys().collect::<Vec<_>>(), ["config.json.part"]);
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn an_update_switches_versions_at_once_and_the_same_commit_keeps_edited_files() {
    let single = plain_repo();
    let mut sharded = single.clone();
    sharded.remove(WEIGHTS);
    sharded.extend(files(&[
        (
            "model.safetensors.index.json",
            b"{\"weight_map\": {\"x\": \"s-1.safetensors\"}}",
        ),
        ("s-1.safetensors", &blob(20)),
    ]));
    let shard_requests = AtomicUsize::new(0);
    let server = Server::start(move |r| {
        // The branch `next` is another commit of the same repo. Its shard is missing at first.
        let next = "f".repeat(40);
        if r.path.ends_with("s-1.safetensors") && shard_requests.fetch_add(1, Ordering::SeqCst) == 0
        {
            return reply(404, "");
        }
        if r.path.contains("/revision/next") {
            return reply(200, listing(&sharded, &next).to_string());
        }
        let as_main = Request {
            path: r.path.replace(&next, COMMIT),
            headers: r.headers.clone(),
        };
        let files = if r.path.contains(&next) {
            &sharded
        } else {
            &single
        };
        answer(files, &as_main)
    });
    let hub = hub(&server);
    let plan = hub.plan(&repo(), "main", "", false).unwrap();
    let dir = temp_dir("update");
    hub.download(&plan, &dir).unwrap();

    std::fs::write(dir.join("tokenizer_config.json"), "{\"edited\": 1}").unwrap();
    std::fs::write(dir.join("mine.txt"), "notes").unwrap();
    std::fs::write(dir.join(WEIGHTS), blob(99)).unwrap();
    hub.download(&plan, &dir).unwrap();
    let on_disk = tree(&dir);
    assert_eq!(on_disk["tokenizer_config.json"], b"{\"edited\": 1}");
    assert_eq!(
        on_disk[WEIGHTS],
        blob(1),
        "damaged weights are downloaded again"
    );

    let next = hub.plan(&repo(), "next", "", false).unwrap();
    hub.download(&next, &dir).unwrap_err();
    let mut after_failure = tree(&dir);
    after_failure.retain(|name, _| !name.ends_with(".part"));
    assert_eq!(
        after_failure, on_disk,
        "a failed update leaves the old version whole"
    );

    // A switch that stops in the middle leaves files of both versions, so no record may say that
    // the directory is complete.
    std::fs::create_dir_all(dir.join("s-1.safetensors/x")).unwrap();
    hub.download(&next, &dir).unwrap_err();
    assert_ne!(tree(&dir), on_disk, "the switch had begun");
    assert_eq!(SourceRecord::load(&dir), None);
    std::fs::remove_dir_all(dir.join("s-1.safetensors")).unwrap();

    hub.download(&next, &dir).unwrap();
    let on_disk = tree(&dir);
    assert!(
        !on_disk.contains_key(WEIGHTS),
        "a loader would pick the stale weights"
    );
    assert_eq!(on_disk["s-1.safetensors"], blob(20));
    assert_eq!(on_disk["tokenizer_config.json"], b"{}");
    assert_eq!(
        on_disk["tokenizer_config.json.before-update"],
        b"{\"edited\": 1}"
    );
    assert_eq!(on_disk["mine.txt"], b"notes");
    let mut record = SourceRecord::load(&dir).unwrap();
    assert_eq!(record.revision, "f".repeat(40));

    // An import recorded a file of another commit. The Hub knows the size of the right one.
    let wrong = b"{\"from\": \"another commit\"}";
    let name = "tokenizer_config.json";
    record.files.insert(name.into(), sha256_hex(wrong));
    std::fs::write(dir.join(name), wrong).unwrap();
    let record = serde_json::to_string(&record).unwrap();
    std::fs::write(dir.join(SourceRecord::FILE), record).unwrap();
    hub.download(&next, &dir).unwrap();
    assert_eq!(tree(&dir)[name], b"{}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_directory_holds_one_checkpoint() {
    let server = Server::start(|r| answer(&plain_repo(), r));
    let hub = hub(&server);
    let mut plan = hub.plan(&repo(), "main", "", false).unwrap();
    let dir = temp_dir("taken");
    refuse_shards(&plan).unwrap();
    refuse_other_model(&dir, &plan).unwrap();
    hub.download(&plan, &dir).unwrap();
    refuse_other_model(&dir, &plan).unwrap();
    plan.subfolder = "large".into();
    let refused = refuse_other_model(&dir, &plan).unwrap_err().to_string();
    assert!(refused.contains("org/model/large"), "{refused}");
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn the_download_command_needs_no_hf_cli_and_reports_new_weights() {
    let version = Arc::new(AtomicUsize::new(1));
    let served = version.clone();
    let server = Server::start(move |r| {
        let mut repo = plain_repo();
        match served.load(Ordering::SeqCst) {
            3 => {
                repo.remove(WEIGHTS);
                let index = b"{\"weight_map\": {\"x\": \"s-1.safetensors\"}}";
                repo.insert("model.safetensors.index.json".into(), index.to_vec());
                repo.insert("s-1.safetensors".into(), blob(3));
            }
            version => _ = repo.insert(WEIGHTS.into(), tensor(version as u8)),
        }
        answer(&repo, r)
    });
    let home = temp_dir("command");
    let run = |args: &[&str]| {
        let out = std::process::Command::new(env!("CARGO_BIN_EXE_lemmata"))
            // With no PATH there is no `hf` and no `uvx`.
            .env_clear()
            .env("HOME", &home)
            .env("HF_ENDPOINT", &server.url)
            .args(["models", "download", "hf:org/model"])
            .args(args)
            .current_dir(&home)
            .output()
            .unwrap();
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        (out.status.success(), text(&out.stdout), text(&out.stderr))
    };
    let dir = home.join(".cache/lemmata/models/hf/org--model");

    let (ok, out, err) = run(&["--dry-run"]);
    assert!(ok, "{err}");
    assert!(out.contains(&COMMIT[..8]) && out.contains(WEIGHTS), "{out}");
    let (ok, out_json, err) = run(&["--dry-run", "--json"]);
    assert!(ok, "{err}");
    assert!(
        out_json.contains(COMMIT) && out_json.contains(WEIGHTS),
        "{out_json}"
    );
    assert!(!dir.exists());

    let (ok, out, err) = run(&[]);
    assert!(ok, "{err}");
    assert!(out.contains("-c hf:org/model"), "{out}");
    assert_eq!(SourceRecord::load(&dir).unwrap().revision, COMMIT);
    // Only weights that replace others need new temperatures.
    let (_, _, again) = run(&[]);
    for err in [err, again] {
        assert!(!err.contains("lemmata calibrate"), "{err}");
    }
    version.store(2, Ordering::SeqCst);
    let (ok, _, err) = run(&[]);
    assert!(ok && err.contains("lemmata calibrate"), "{err}");
    let fitted = "Temperatures, probes, OOD profiles, defer policies, and ensembles";
    assert!(err.contains(fitted), "{err}");

    // lemmata cannot load shards, so they are refused before they are fetched.
    version.store(3, Ordering::SeqCst);
    let (ok, _, err) = run(&[]);
    assert!(!ok && err.contains("--raw"), "{err}");
    assert_eq!(server.count("s-1.safetensors"), 0);
    assert_eq!(tree(&dir)[WEIGHTS], tensor(2));

    // `-c hf:` finds only the model home, and `-c laya-en` is another model.
    version.store(1, Ordering::SeqCst);
    let of_english = home.join(".cache/lemmata/models/laya");
    for dir in ["mine", of_english.to_str().unwrap()] {
        let (_, out, err) = run(&["--target-dir", dir]);
        assert!(out.contains(&format!("-c {dir}`")), "{out}{err}");
    }
    // Other projects read that cache, also when this is its first file.
    let (ok, _, err) = run(&["--target-dir", ".cache/huggingface/hub/x"]);
    assert!(!ok && err.contains("Hugging Face cache"), "{err}");
    assert!(!home.join(".cache/huggingface").exists());
    std::fs::remove_dir_all(home).unwrap();
}

#[test]
fn two_downloads_into_one_directory_take_turns() {
    let server = weights_server(|r, _, body| {
        std::thread::sleep(Duration::from_millis(300));
        ranged(r, body)
    });
    let dir = temp_dir("two");
    let hub = hub(&server);
    let plan = hub.plan(&repo(), "main", "", false).unwrap();
    std::thread::scope(|s| {
        let runs = [0, 1].map(|_| s.spawn(|| hub.download(&plan, &dir).unwrap()));
        let [a, b] = runs.map(|run| run.join().unwrap());
        assert_eq!(a, b);
    });
    assert_eq!(
        weight_ranges(&server).len(),
        1,
        "the second one finds the first one's files"
    );
    assert_eq!(tree(&dir)[WEIGHTS], blob(1));
    std::fs::remove_dir_all(dir).unwrap();
}

// --- untrusted names, redirects, and the token -------------------------------------------------

#[test]
fn hostile_names_are_refused_wherever_they_come_from() {
    for name in [
        "../evil.json",
        "/etc/evil.json",
        "a//b.json",
        "a/./b.json",
        "a/../../b.json",
        "a\\..\\b.json",
        "",
        "dir/",
        "x\u{1b}[2J.json",
    ] {
        let mut repo_files = plain_repo();
        repo_files.insert(name.to_string(), b"{}".to_vec());
        let server = Server::start(move |r| answer(&repo_files, r));
        let error = hub(&server).plan(&repo(), "main", "", true).unwrap_err();
        let error = format!("{error:#}");
        assert!(error.contains("unsafe file name"), "{name:?}: {error}");
        assert!(!error.contains(|c: char| c.is_control()), "{error:?}");
        assert_eq!(
            server.requests().len(),
            1,
            "nothing is fetched after {name:?}"
        );
    }

    // The same names inside the repo's own JSON, and names that are safe but not there.
    let bad_index = |shard: &str| {
        let mut f = plain_repo();
        f.remove(WEIGHTS);
        let index = json!({"weight_map": {"x": shard}}).to_string();
        f.insert("model.safetensors.index.json".into(), index.into_bytes());
        f
    };
    let bad_config = |file: &str| {
        let mut f = plain_repo();
        let config = json!({"model_type": "modernbert", "decision_weights": {"head": file}});
        f.insert("config.json".into(), config.to_string().into_bytes());
        f
    };
    for (repo_files, says) in [
        (bad_index("../../evil.safetensors"), "unsafe file name"),
        (bad_index("/tmp/evil.safetensors"), "unsafe file name"),
        (bad_index("absent.safetensors"), "does not have"),
        (bad_index("weights.bin"), "downloads only"),
        (bad_config("../evil.safetensors"), "unsafe file name"),
        (bad_config("absent.safetensors"), "does not have"),
        (bad_config("assets/head.safetensors"), "downloads only"),
    ] {
        let server = Server::start(move |r| answer(&repo_files, r));
        let error = format!(
            "{:#}",
            hub(&server).plan(&repo(), "main", "", false).unwrap_err()
        );
        assert!(error.contains(says), "{error}");
        assert_eq!(server.count(".safetensors"), 0);
    }

    // Listings that no real repo has.
    let one = |name: &str, size: Value, sha: &str| json!({"rfilename": name, "size": size, "lfs": {"sha256": sha}});
    let sha = "a".repeat(64);
    for (siblings, says) in [
        (
            json!([one("a.json", json!(1), &sha), one("a.json", json!(2), &sha)]),
            "twice",
        ),
        (
            json!([one("a.json", json!(1), &sha), one("A.json", json!(2), &sha)]),
            "is taken",
        ),
        (
            json!([one("LEMMATA_source.json", json!(1), &sha)]),
            "is taken",
        ),
        (json!([one("a.json", json!(1), "../../x")]), "SHA-256"),
        (json!([one("a.json", json!(-1), &sha)]), "not the JSON"),
        (json!([one("a.json", Value::Null, &sha)]), "no size"),
        (json!("text"), "not the JSON"),
    ] {
        let body = json!({"sha": COMMIT, "siblings": siblings}).to_string();
        let server = Server::start(move |_| reply(200, body.clone()));
        let error = format!(
            "{:#}",
            hub(&server).plan(&repo(), "main", "", true).unwrap_err()
        );
        assert!(error.contains(says), "{error}");
    }
    let server = Server::start(|_| reply(200, "{\"sha\": \"main\", \"siblings\": []}"));
    let error = hub(&server).plan(&repo(), "main", "", true).unwrap_err();
    assert!(
        error.to_string().contains("did not name a commit"),
        "{error}"
    );
    let server = Server::start(|_| reply(200, vec![b' '; (16 << 20) + 1]));
    let error = hub(&server).plan(&repo(), "main", "", true).unwrap_err();
    assert!(error.to_string().contains("larger than"), "{error}");
}

#[cfg(unix)]
#[test]
fn a_symlink_in_the_target_does_not_lead_out_of_it() {
    use std::os::unix::fs::symlink;
    let mut repo_files = plain_repo();
    repo_files.insert("tokenizer/tokenizer.json".into(), b"{}".to_vec());
    let server = Server::start(move |r| answer(&repo_files, r));
    let hub = hub(&server);
    let plan = hub.plan(&repo(), "main", "", false).unwrap();

    let outside = temp_dir("outside");
    let victim = outside.join("victim");
    std::fs::write(&victim, "untouched").unwrap();
    let dir = temp_dir("symlink");
    symlink(&outside, dir.join("tokenizer")).unwrap();
    let error = hub.download(&plan, &dir).unwrap_err().to_string();
    assert!(error.contains("symlink"), "{error}");
    assert_eq!(server.count(".safetensors"), 0);

    // Links in the place of a file, and of its partial file, are replaced and not followed.
    std::fs::remove_file(dir.join("tokenizer")).unwrap();
    symlink(&victim, dir.join(WEIGHTS)).unwrap();
    symlink(&victim, dir.join("model.safetensors.part")).unwrap();
    hub.download(&plan, &dir).unwrap();
    assert!(dir.join(WEIGHTS).symlink_metadata().unwrap().is_file());
    assert_eq!(tree(&dir)[WEIGHTS], blob(1));
    assert_eq!(tree(&outside), files(&[("victim", b"untouched")]));
    std::fs::remove_dir_all(dir).unwrap();
    std::fs::remove_dir_all(outside).unwrap();
}

#[test]
fn the_token_goes_to_the_endpoint_only_and_is_never_shown() {
    let bearer = format!("Bearer {TOKEN}");
    let cdn = Server::start(|r| ranged(r, &blob(1)));
    let (cdn_url, repo_files) = (cdn.url.clone(), plain_repo());
    let server = Server::start(move |r| match r.path.as_str() {
        // As the Hub does: another host for weights, and a relative path for small files.
        p if p.ends_with(WEIGHTS) => redirect(format!("{cdn_url}/signed/blob?X-Sig=1")),
        p if p.ends_with("/tokenizer_config.json") => redirect("/api/resolve-cache/t".into()),
        "/api/resolve-cache/t" => reply(200, "{}"),
        _ => answer(&repo_files, r),
    });
    let hub = hub_with(&server, &[("HF_TOKEN", Path::new(TOKEN))]);
    assert!(hub.has_token());
    let plan = hub.plan(&repo(), "main", "", false).unwrap();
    let dir = temp_dir("token");
    std::fs::write(dir.join("model.safetensors.part"), &blob(1)[..1000]).unwrap();
    hub.download(&plan, &dir).unwrap();

    assert!(server.count("/api/resolve-cache/t") == 1);
    for r in server.requests() {
        assert_eq!(
            r.header("authorization"),
            Some(bearer.as_str()),
            "{}",
            r.path
        );
    }
    let to_cdn = cdn.requests();
    assert_eq!(to_cdn.len(), 1);
    assert_eq!(to_cdn[0].header("authorization"), None);
    assert!(!format!("{to_cdn:?}").contains(TOKEN));
    assert_eq!(to_cdn[0].header("range"), Some("bytes=1000-"));
    assert!(!format!("{hub:?}").contains(TOKEN));
    for body in tree(&dir).values() {
        assert!(!String::from_utf8_lossy(body).contains(TOKEN));
    }
    std::fs::remove_dir_all(dir).unwrap();

    // A server that repeats the token in its answer does not get it printed.
    for status in [200, 400, 401, 403, 404] {
        let server = Server::start(move |r| {
            let echo = r.header("authorization").unwrap_or_default().to_string();
            let mut r = reply(status, format!("{{\"sha\": 1, \"error\": \"{echo}\"}}"));
            r.headers.push(("X-Error-Code", echo.clone()));
            r.headers.push(("X-Error-Message", echo));
            r
        });
        let hub = hub_with(&server, &[("HF_TOKEN", Path::new(TOKEN))]);
        let error = hub.plan(&repo(), "main", "", false).unwrap_err();
        assert!(!format!("{error:?}").contains(TOKEN), "{error:?}");
        assert_eq!(server.requests().len(), 1, "HTTP {status} is final");
    }
    let bad = Hub::from_env_with(|n| (n == "HF_TOKEN").then(|| "hf_bad\nX-Injected: 1".into()));
    let error = format!("{:?}", bad.unwrap_err());
    assert!(
        !error.contains("hf_bad") && error.contains("HF_TOKEN"),
        "{error}"
    );
}

#[test]
fn the_token_and_the_endpoint_come_from_the_environment() {
    let home = temp_dir("home");
    let hf_home = home.join("hf");
    let default = home.join(".cache/huggingface");
    std::fs::create_dir_all(&hf_home).unwrap();
    std::fs::create_dir_all(&default).unwrap();
    std::fs::write(default.join("token"), "from_default\n").unwrap();
    let repo_files = plain_repo();
    let server = Server::start(move |r| answer(&repo_files, r));
    let sent = |vars: &[(&str, &Path)]| {
        let hub = hub_with(&server, vars);
        hub.plan(&repo(), "main", "", true).unwrap();
        let last = server.requests().pop().unwrap();
        last.header("authorization").map(str::to_string)
    };
    let (home_var, hf_var) = (("HOME", home.as_path()), ("HF_HOME", hf_home.as_path()));
    assert_eq!(sent(&[]), None);
    assert_eq!(sent(&[home_var]).unwrap(), "Bearer from_default");
    assert_eq!(sent(&[home_var, hf_var]).unwrap(), "Bearer from_default");
    std::fs::write(hf_home.join("token"), "from_hf_home").unwrap();
    assert_eq!(sent(&[home_var, hf_var]).unwrap(), "Bearer from_hf_home");
    let env_token = ("HF_TOKEN", Path::new("from_env"));
    assert_eq!(
        sent(&[home_var, hf_var, env_token]).unwrap(),
        "Bearer from_env"
    );
    std::fs::remove_dir_all(home).unwrap();

    for bad in [
        "ftp://h",
        "h:80",
        "https://",
        "https://u:secret@h",
        "https://h/?k=secret",
    ] {
        let hub = Hub::from_env_with(|n| (n == "HF_ENDPOINT").then(|| bad.into()));
        let error = hub.unwrap_err().to_string();
        assert!(
            error.contains("HF_ENDPOINT") && !error.contains("secret"),
            "{error}"
        );
    }
}

// --- the Hugging Face cache --------------------------------------------------------------------

#[cfg(unix)]
#[test]
fn the_hugging_face_cache_is_reused_and_never_changed() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};
    let cached = plain_repo();
    let mut on_hub = cached.clone();
    on_hub.insert("adapter_config.json".into(), b"{}".to_vec());
    on_hub.insert("adapter_model.safetensors".into(), blob(30));
    let served = on_hub.clone();
    let server = Server::start(move |r| answer(&served, r));

    // The real layout: a snapshot of relative symlinks to blobs named by hash.
    let home = temp_dir("cache");
    let repo_dir = home.join("hub/models--org--model");
    let snapshot = repo_dir.join("snapshots").join(COMMIT);
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::create_dir_all(repo_dir.join("blobs")).unwrap();
    let blob_of = |body: &[u8]| repo_dir.join("blobs").join(sha256_hex(body));
    for (name, body) in &cached {
        std::fs::write(blob_of(body), body).unwrap();
        symlink(
            format!("../../blobs/{}", sha256_hex(body)),
            snapshot.join(name),
        )
        .unwrap();
    }
    // Not in the snapshot, but another commit brought the same bytes.
    std::fs::write(blob_of(&blob(30)), blob(30)).unwrap();
    // `hf` makes its blobs read-only.
    for blob in std::fs::read_dir(repo_dir.join("blobs")).unwrap() {
        let read_only = std::fs::Permissions::from_mode(0o444);
        std::fs::set_permissions(blob.unwrap().path(), read_only).unwrap();
    }
    let state = || {
        let mut all: Vec<_> = tree(&home).into_iter().collect();
        for (name, body) in &mut all {
            let meta = home.join(&*name).metadata().unwrap();
            body.extend(format!("{} {}", meta.mtime_nsec(), meta.mode()).bytes());
        }
        all
    };
    let before = state();

    let hub = hub_with(&server, &[("HF_HOME", &home)]);
    let plan = hub.plan(&repo(), "main", "", false).unwrap();
    let dir = temp_dir("from_cache");
    hub.download(&plan, &dir).unwrap();
    assert_eq!(
        server.count(".safetensors"),
        0,
        "the weights come from the cache"
    );
    let mut on_disk = tree(&dir);
    on_disk.remove(SourceRecord::FILE);
    assert_eq!(on_disk, on_hub);
    // `calibrate`, `finetune merge`, and train.py write in place. That must work, and a hard link
    // would carry it into the cache.
    for name in on_hub.keys() {
        std::fs::write(dir.join(name), "written in place").unwrap();
    }
    assert_eq!(state(), before);

    hub.download(&plan, &dir).unwrap();
    assert_eq!(std::fs::read(dir.join(WEIGHTS)).unwrap(), blob(1));
    assert_eq!(state(), before);

    // A damaged blob is not used, and not repaired either.
    std::fs::remove_file(blob_of(&blob(1))).unwrap();
    std::fs::write(blob_of(&blob(1)), blob(66)).unwrap();
    let damaged = state();
    let second = temp_dir("bad_cache");
    hub.download(&plan, &second).unwrap();
    assert_eq!(std::fs::read(second.join(WEIGHTS)).unwrap(), blob(1));
    assert_eq!(server.count(WEIGHTS), 1);
    assert_eq!(state(), damaged);

    symlink(&repo_dir, second.join("link")).unwrap();
    for inside in [repo_dir.join("mine"), second.join("link/new/mine")] {
        let error = hub.download(&plan, &inside).unwrap_err();
        assert!(error.to_string().contains("never writes"), "{error}");
    }
    assert_eq!(state(), damaged);
    assert!(!repo_dir.join("mine").exists() && !repo_dir.join("new").exists());
    for d in [home, dir, second] {
        std::fs::remove_dir_all(d).unwrap();
    }
}

// --- search ------------------------------------------------------------------------------------

#[test]
fn search_encodes_the_query_and_returns_repos_that_hf_can_name() {
    let server = Server::start(|_| {
        let hit = |id: &str| {
            json!({"id": id, "likes": 3, "downloads": 70, "createdAt": "x",
                                    "pipeline_tag": "text-classification", "tags": ["en\u{1b}[2J"]})
        };
        reply(
            200,
            json!([
                hit("gpt2"),
                hit("../x"),
                hit("org/a"),
                hit("org/b"),
                hit("org/c")
            ])
            .to_string(),
        )
    });
    let hits = hub(&server)
        .search("a b&c", 2, &["zero-shot-classification", "en"])
        .unwrap();
    assert_eq!(
        hits.iter().map(|h| h.repo_id.as_str()).collect::<Vec<_>>(),
        ["org/a", "org/b"]
    );
    assert_eq!((hits[0].downloads, hits[0].likes), (70, 3));
    assert_eq!(hits[0].pipeline_tag.as_deref(), Some("text-classification"));
    assert_eq!(hits[0].tags, ["en"]);
    assert_eq!(
        server.requests()[0].path,
        "/api/models?search=a%20b%26c&limit=2&sort=downloads&direction=-1&filter=zero-shot-classification&filter=en"
    );
}
