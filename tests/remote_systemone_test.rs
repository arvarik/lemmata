//! The System One client against a mock server on 127.0.0.1: what it sends, what it believes, and
//! what it keeps secret.

use lemmata::model::Question;
use lemmata::model::remote::{RemoteClient, RemoteOptions, RemoteSpec, check_in_file, shared};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const KEY: &str = "sk-neverShowThisKey0123";

// --- the mock server ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Request {
    path: String,
    headers: BTreeMap<String, String>,
    body: Value,
}

struct Reply {
    status: u16,
    headers: Vec<(&'static str, String)>,
    body: String,
    /// Close the connection after this many bytes of the body.
    cut: Option<usize>,
}

fn reply(status: u16, body: impl ToString) -> Reply {
    Reply {
        status,
        headers: Vec::new(),
        body: body.to_string(),
        cut: None,
    }
}

fn with_header(mut r: Reply, name: &'static str, value: &str) -> Reply {
    r.headers.push((name, value.to_string()));
    r
}

struct Server {
    url: String,
    log: Arc<Mutex<Vec<Request>>>,
}

impl Server {
    /// `answer` gets every request, the fixed first question of a connection included.
    fn raw(answer: impl Fn(&Request) -> Reply + Send + Sync + 'static) -> Self {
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

    /// `answer` gets the requests after the first question.
    fn start(answer: impl Fn(&Request) -> Reply + Send + Sync + 'static) -> Self {
        Self::raw(move |r| match is_first(r) {
            true => reply(200, connected("m")),
            false => answer(r),
        })
    }

    fn requests(&self) -> Vec<Request> {
        self.log.lock().unwrap().clone()
    }

    /// How many requests came after the first question.
    fn asked(&self) -> usize {
        self.requests().iter().filter(|r| !is_first(r)).count()
    }
}

fn is_first(r: &Request) -> bool {
    r.body["questions"]["check"].is_object()
}

/// The answer to the first question, from a server that reports `model`.
fn connected(model: &str) -> Value {
    json!({"model": model, "answers": {"check": {"type": "noul", "noul": 0.9}}})
}

fn read_request(stream: &TcpStream) -> Request {
    let mut reader = BufReader::new(stream);
    let mut lines = Vec::new();
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
            break;
        }
        lines.push(line.trim().to_string());
    }
    let headers: BTreeMap<String, String> = lines
        .iter()
        .skip(1)
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.to_ascii_lowercase(), value.trim().to_string()))
        .collect();
    let size = headers.get("content-length").and_then(|n| n.parse().ok());
    let mut body = vec![0; size.unwrap_or(0)];
    let _ = reader.read_exact(&mut body);
    let first = lines.first().cloned().unwrap_or_default();
    Request {
        path: first.split(' ').nth(1).unwrap_or_default().to_string(),
        headers,
        body: serde_json::from_slice(&body).unwrap_or_default(),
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
    let _ = stream.write_all(&reply.body.as_bytes()[..sent]);
}

// --- what the tests ask ------------------------------------------------------------------------

fn connect_with(
    spec: &str,
    key: Option<&str>,
    options: &RemoteOptions,
) -> anyhow::Result<RemoteClient> {
    let spec = RemoteSpec::parse(spec)?.expect("a URL");
    RemoteClient::connect_with_env(&spec, options, |name| {
        key.filter(|_| name == "LEMMATA_REMOTE_API_KEY")
            .map(Into::into)
    })
}

fn connect(server: &Server) -> RemoteClient {
    connect_with(
        &format!("{}|m", server.url),
        Some(KEY),
        &RemoteOptions::default(),
    )
    .unwrap()
}

fn questions() -> BTreeMap<String, Question> {
    serde_json::from_value(json!({
        "team": {"type": "choice", "instructions": "Which team?",
                 "criteria": {"sales": "wants to buy", "billing": null, "tech": "a bug: any"},
                 "hypothesis_template": "This is about {}."},
        "tone": {"type": "score", "instructions": "How angry?",
                 "criteria": ["calm", "annoyed", "angry"]},
        "urgent": {"type": "noul", "instructions": "Is it urgent?",
                   "criteria": {"true": "today", "false": "can wait"}},
    }))
    .unwrap()
}

/// A right answer to `questions`, in an order of its own.
fn good() -> Value {
    json!({
        "model": "m",
        "answers": {
            "urgent": {"type": "noul", "noul": 0.25},
            "tone": {"type": "score", "score": 0.4, "confidence": 0.65,
                     "probabilities": {"2": 0.1, "0": 0.7, "1": 0.2}},
            "team": {"type": "choice", "choice": "billing", "confidence": 0.9,
                     "probabilities": {"billing": 0.9, "tech": 0.06, "sales": 0.04}},
        },
        "usage": {"input_tokens": 42, "output_tokens": 3},
    })
}

// --- the contract ------------------------------------------------------------------------------

#[test]
fn questions_go_out_as_the_contract_has_them_and_probabilities_come_back_in_option_order() {
    let server = Server::start(|_| reply(200, good()));
    let client = connect(&server);
    let got = client.ask("The site is down", &questions()).unwrap();
    assert_eq!(got.probabilities["team"], [0.04, 0.9, 0.06]);
    assert_eq!(got.probabilities["tone"], [0.7, 0.2, 0.1]);
    assert_eq!(got.probabilities["urgent"], [0.75, 0.25]);
    assert_eq!((got.input_tokens, got.truncated), (42, false));
    assert!(got.abstained.is_empty());

    // Compared as text, because the order of the options is a part of the question.
    let wire = json!({"model": "m", "state": "The site is down", "questions": {
        "team": {"type": "choice", "instructions": "Which team?",
                 "criteria": {"sales": "wants to buy", "billing": null, "tech": "a bug: any"}},
        "tone": {"type": "score", "instructions": "How angry?",
                 "criteria": ["calm", "annoyed", "angry"]},
        "urgent": {"type": "noul", "instructions": "Is it urgent?",
                   "criteria": {"true": "today", "false": "can wait"}},
    }});
    let sent = server.requests();
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[1].body.to_string(), wire.to_string());
    assert!(
        !sent[0].body.to_string().contains("site"),
        "the first request goes out before the server has shown what it is, so it holds no text"
    );
    for request in &sent {
        assert_eq!(request.path, "/v1/systemone");
        assert_eq!(request.headers["authorization"], format!("Bearer {KEY}"));
    }

    // The other spellings that a schema may use.
    let listed: BTreeMap<String, Question> = serde_json::from_value(json!({
        "team": {"type": "choice", "instructions": "Which team?",
                 "criteria": ["sales: wants to buy", "billing", "tech: a bug: any"]},
        "tone": {"type": "score", "instructions": "How angry?"},
        "urgent": {"type": "noul", "instructions": "Is it urgent?"},
    }))
    .unwrap();
    client.ask("x", &listed).unwrap();
    let sent = server.requests()[2].body["questions"].clone();
    assert_eq!(
        sent["team"]["criteria"].to_string(),
        wire["questions"]["team"]["criteria"].to_string()
    );
    assert_eq!(sent["tone"]["criteria"].as_array().unwrap().len(), 3);
    assert!(sent["urgent"].get("criteria").is_none());

    let mut twins = Question::new_choice("?", vec!["a".into(), "b".into()]);
    twins.criteria = Some(json!(["a: one", "a: two"]));
    let twins = BTreeMap::from([("q".to_string(), twins)]);
    let error = format!("{:#}", client.ask("x", &twins).unwrap_err());
    assert!(error.contains("each with its own label"), "{error}");
}

#[test]
fn the_shapes_of_other_servers_are_read() {
    let body = Arc::new(Mutex::new(good()));
    let served = body.clone();
    let server = Server::start(move |_| reply(200, served.lock().unwrap()));
    let client = connect(&server);
    let ask = |change: &dyn Fn(&mut Value)| {
        *body.lock().unwrap() = good();
        change(&mut body.lock().unwrap());
        client.ask("x", &questions()).unwrap()
    };
    // vLLM names the options of a noul `yes` and `no`.
    let vllm = ask(&|b| {
        b["answers"]["urgent"]["probabilities"] = json!({"yes": 0.25, "no": 0.75});
    });
    assert_eq!(vllm.probabilities["urgent"], [0.75, 0.25]);
    // The example in its documentation has this score, and probabilities whose mean level is 0.4.
    let vllm = ask(&|b| b["answers"]["tone"]["score"] = json!(0.6));
    assert_eq!(vllm.probabilities["tone"], [0.7, 0.2, 0.1]);
    // Rounded to two decimals, a third is 0.33, and equal numbers hide which option won.
    let rounded = ask(&|b| {
        b["answers"]["team"]["probabilities"] =
            json!({"billing": 0.33, "tech": 0.33, "sales": 0.33});
        b["answers"]["team"]["choice"] = json!("tech");
    });
    let team = &rounded.probabilities["team"];
    assert!(team[2] > team[0] && team[2] > team[1], "{team:?}");
    // Laya says when it would rather not decide, and when it cut the text.
    let laya = ask(&|b| {
        b["answers"]["team"]["abstain"] = json!(true);
        b["answers"]["urgent"]["abstain"] = json!(false);
        b["usage"] = json!({"truncated": true, "state_tokens_dropped": 900});
    });
    let said = [("team".to_string(), true), ("urgent".to_string(), false)];
    assert_eq!(laya.abstained, BTreeMap::from(said));
    assert!(laya.truncated);
    assert_eq!(laya.input_tokens, 0, "not reported");
}

#[test]
fn a_wrong_or_partial_answer_is_an_error_and_is_not_asked_again() {
    let body = Arc::new(Mutex::new(String::new()));
    let served = body.clone();
    let server = Server::start(move |_| reply(200, served.lock().unwrap()));
    let client = connect(&server);
    let refused = |name: &str, text: String, why: &str| {
        let before = server.asked();
        *body.lock().unwrap() = text;
        let error = format!("{:#}", client.ask("x", &questions()).expect_err(name));
        assert!(error.contains(why), "{name}: {error}");
        assert_eq!(server.asked(), before + 1, "{name} was asked again");
    };

    type Change = fn(&mut Value);
    let changes: [(&str, Change, &str); 24] = [
        (
            "no answer",
            |a| _ = a.as_object_mut().unwrap().remove("tone"),
            "leaves out the question 'tone'",
        ),
        (
            "an answer too many",
            |a| a["other"] = json!({"type": "noul", "noul": 0.1}),
            "did not ask about",
        ),
        (
            "another type",
            |a| a["tone"]["type"] = json!("choice"),
            "of another type",
        ),
        (
            "a refusal",
            |a| a["tone"] = json!({"type": "refusal"}),
            "refused to answer",
        ),
        (
            "an option less",
            |a| {
                _ = a["team"]["probabilities"]
                    .as_object_mut()
                    .unwrap()
                    .remove("tech")
            },
            "leaves out the option 'tech'",
        ),
        (
            "an option too many",
            |a| a["team"]["probabilities"]["none"] = json!(0.0),
            "did not ask about",
        ),
        (
            "another option",
            |a| a["team"]["probabilities"] = json!({"billing": 0.9, "tech": 0.06, "Sales": 0.04}),
            "did not ask about",
        ),
        (
            "a level less",
            |a| a["tone"]["probabilities"] = json!({"0": 0.7, "1": 0.3}),
            "leaves out the option '2'",
        ),
        (
            "no probabilities",
            |a| a["team"]["probabilities"] = Value::Null,
            "no probabilities",
        ),
        (
            "a sum below 1",
            |a| a["team"]["probabilities"]["billing"] = json!(0.8),
            "sum to 0.9000",
        ),
        (
            "independent scores",
            |a| a["team"]["probabilities"] = json!({"billing": 0.9, "tech": 0.8, "sales": 0.1}),
            "sum to 1.8000",
        ),
        (
            "percent",
            |a| a["team"]["probabilities"] = json!({"billing": 90, "tech": 6, "sales": 4}),
            "not between 0 and 1",
        ),
        (
            "a negative number",
            |a| a["team"]["probabilities"] = json!({"billing": 1.1, "tech": -0.05, "sales": -0.05}),
            "not between 0 and 1",
        ),
        (
            "null",
            |a| a["team"]["probabilities"]["tech"] = Value::Null,
            "not a System One reply",
        ),
        (
            "text",
            |a| a["team"]["probabilities"]["tech"] = json!("0.06"),
            "not a System One reply",
        ),
        (
            "no choice",
            |a| a["team"]["choice"] = Value::Null,
            "no `choice`",
        ),
        (
            "a choice from nowhere",
            |a| a["team"]["choice"] = json!("other"),
            "option that the question does not have",
        ),
        (
            "a choice that is not the top",
            |a| a["team"]["choice"] = json!("sales"),
            "another option is more probable",
        ),
        (
            "a score above the highest level",
            |a| a["tone"]["score"] = json!(2.5),
            "score is 2.5, not between 0 and 2",
        ),
        (
            "a score below 0",
            |a| a["tone"]["score"] = json!(-0.1),
            "score is -0.1, not between 0 and 2",
        ),
        (
            "no score",
            |a| a["tone"]["score"] = Value::Null,
            "no `score`",
        ),
        (
            "a noul above 1",
            |a| a["urgent"]["noul"] = json!(25),
            "not between 0 and 1",
        ),
        (
            "a noul as a boolean",
            |a| a["urgent"]["noul"] = json!(false),
            "not a System One reply",
        ),
        (
            "a noul turned around",
            |a| a["urgent"]["probabilities"] = json!({"yes": 0.75, "no": 0.25}),
            "disagree",
        ),
    ];
    for (name, change, why) in changes {
        let mut body = good();
        change(&mut body["answers"]);
        refused(name, body.to_string(), why);
    }

    // What a JSON library would hide: two equal keys, and numbers that JSON does not have.
    let good = good().to_string();
    let swap = |from: &str, to: &str| {
        assert!(good.contains(from), "{from}");
        good.replacen(from, to, 1)
    };
    let twice = r#""urgent":{"type":"noul","noul":0.99},"urgent":"#;
    refused(
        "an answer twice",
        swap(r#""urgent":"#, twice),
        "the question 'urgent' twice",
    );
    let twice = r#""billing":0.01,"billing":"#;
    refused(
        "an option twice",
        swap(r#""billing":"#, twice),
        "the option 'billing' twice",
    );
    refused("NaN", swap("0.25", "NaN"), "not a System One reply");
    refused("infinity", swap("0.25", "1e999"), "not a System One reply");
    refused("a web page", "<html>".into(), "not a System One reply");
    refused("nothing", "{}".into(), "not a System One reply");
}

#[test]
fn a_reply_has_a_size_limit() {
    let server = Server::start(|_| reply(200, " ".repeat((4 << 20) + 1)));
    let error = connect(&server).ask("x", &questions()).unwrap_err();
    assert!(
        format!("{error:#}").contains("larger than 4 MiB"),
        "{error:#}"
    );
    assert_eq!(server.asked(), 1);
}

// --- the key and the texts ---------------------------------------------------------------------

#[test]
fn the_key_and_the_texts_go_to_the_named_server_only() {
    let elsewhere = Server::raw(|_| reply(200, good()));
    let to = format!("{}/v1/systemone", elsewhere.url);
    for status in [301, 302, 303, 307, 308] {
        let to = to.clone();
        let server = Server::start(move |_| with_header(reply(status, ""), "Location", &to));
        let error = connect(&server).ask("x", &questions()).unwrap_err();
        assert!(
            format!("{error:#}").contains("Name the final address"),
            "{error:#}"
        );
        assert_eq!(server.asked(), 1);
    }
    assert_eq!(elsewhere.requests().len(), 0);

    // No key, no header.
    let server = Server::start(|_| reply(200, good()));
    let spec = format!("{}|m", server.url);
    connect_with(&spec, None, &RemoteOptions::default()).unwrap();
    assert!(!server.requests()[0].headers.contains_key("authorization"));
}

#[test]
fn the_key_is_never_shown() {
    let said = Arc::new(Mutex::new((400, String::new())));
    let served = said.clone();
    let server = Server::start(move |_| {
        let (status, text) = served.lock().unwrap().clone();
        reply(status, json!({"error": {"message": text}}))
    });
    let client = connect(&server);
    let ask = |status: u16, text: &str| {
        *said.lock().unwrap() = (status, text.to_string());
        let error = client.ask("x", &questions()).unwrap_err();
        format!("{error:#} {error:?}")
    };
    let hidden = |text: &str| !text.contains("neverShow") && !text.contains("0123");

    // The reason of a refusal helps, so it is shown, but not when it quotes the key.
    let error = ask(400, "question 'team' has\u{1b}[2J too many options");
    assert!(
        error.contains("It says: question 'team' has[2J too many options"),
        "{error}"
    );
    let error = ask(400, &format!("bad header: Bearer {KEY}"));
    assert!(hidden(&error) && error.contains("HTTP 400"), "{error}");
    let error = ask(422, &format!("bad header: {}***0123", &KEY[..11]));
    assert!(hidden(&error) && error.contains("HTTP 422"), "{error}");
    let error = ask(401, "Incorrect API key provided: sk-ne***23");
    assert!(
        error.contains("refused the key in LEMMATA_REMOTE_API_KEY"),
        "{error}"
    );
    assert!(!error.contains("sk-ne"), "{error}");

    let shown = format!("{client:?} {} {:?}", client.identity(), client.identity());
    assert!(hidden(&shown), "{shown}");
    assert!(!client.identity().to_string().contains("127.0.0.1"));

    let options = RemoteOptions::default();
    let bad = connect_with(&format!("{}|m", server.url), Some("never\nShow"), &options);
    let error = format!("{:#}", bad.unwrap_err());
    assert!(
        error.contains("Set it again") && !error.contains("Show"),
        "{error}"
    );

    // A server that repeats the key as its model name would put it into every record.
    let server = Server::raw(|_| reply(200, connected(KEY)));
    let bad = connect_with(&format!("{}|m", server.url), Some(KEY), &options);
    let error = format!("{:#}", bad.unwrap_err());
    assert!(
        error.contains("names the API key") && hidden(&error),
        "{error}"
    );
}

#[test]
fn http_is_for_this_machine_unless_the_flag_says_otherwise() {
    let strict = RemoteOptions::default();
    for host in [
        "192.0.2.1:8000",
        "gpu.example",
        "localhost.example",
        "127.0.0.1.example",
        "[2001:db8::1]:8000",
    ] {
        let error = connect_with(&format!("http://{host}|m"), Some(KEY), &strict).unwrap_err();
        assert!(
            error.to_string().contains("--remote-allow-http"),
            "{host}: {error}"
        );
    }
    // 0.0.0.0 reaches this machine, but does not name it.
    let server = Server::raw(|_| reply(200, connected("m")));
    let spec = format!("{}|m", server.url.replace("127.0.0.1", "0.0.0.0"));
    assert!(connect_with(&spec, None, &strict).is_err());
    assert_eq!(server.requests().len(), 0);
    let allow = RemoteOptions {
        allow_http: true,
        ..strict
    };
    connect_with(&spec, None, &allow).unwrap();
    assert_eq!(server.requests().len(), 1);
}

/// A climb plan or an ensemble file from someone else must not choose who gets the texts and the
/// key. Every user of this machine can listen on one of its ports, so none is an exception.
#[test]
fn a_file_names_a_server_only_with_the_flag() {
    let check = |spec: &str| check_in_file(spec, "plan.json".as_ref());
    for spec in ["english", "hf:org/model"] {
        check(spec).unwrap();
    }
    for spec in [
        "https://models.example|m",
        "http://192.0.2.1|m",
        "http://127.0.0.1:8000|m",
        "http://localhost|m",
        "http://[::1]:8000|m",
    ] {
        let error = check(spec).unwrap_err().to_string();
        assert!(
            error.contains("plan.json") && error.contains("--remote-allow-in-files"),
            "{error}"
        );
    }
    assert!(check("https://user:secret@models.example|m").is_err());
}

/// Run `test` of this file again in a process of its own, with these environment variables.
fn again(test: &str, vars: &[(&str, &str)]) {
    let mut child = std::process::Command::new(std::env::current_exe().unwrap());
    child.args(["--exact", test]).env("LEMMATA_TEST_CHILD", "1");
    child.env_remove("NO_PROXY").env_remove("no_proxy");
    let ran = child.envs(vars.iter().copied()).output().unwrap();
    let said = String::from_utf8_lossy(&ran.stdout);
    assert!(ran.status.success() && said.contains("1 passed"), "{said}");
}

/// The value of a variable in the process that `again` started.
fn given(name: &str) -> Option<String> {
    std::env::var_os("LEMMATA_TEST_CHILD")?;
    std::env::var(name).ok()
}

/// ureq takes a proxy from the environment, and an http request would show it the key and the text.
#[test]
fn a_proxy_never_sees_an_http_request() {
    if let Some(url) = given("SERVER") {
        connect_with(&format!("{url}|m"), Some(KEY), &RemoteOptions::default()).unwrap();
        return;
    }
    let server = Server::raw(|_| reply(200, connected("m")));
    let proxy = Server::raw(|_| reply(200, connected("m")));
    let vars = ["ALL_PROXY", "HTTP_PROXY", "http_proxy"].map(|name| (name, proxy.url.as_str()));
    let vars = [&vars[..], &[("SERVER", &server.url)]].concat();
    again("a_proxy_never_sees_an_http_request", &vars);
    assert_eq!((server.requests().len(), proxy.requests().len()), (1, 0));
}

/// `compare` can name two servers, and there is one key.
#[test]
fn one_key_does_not_go_to_two_servers() {
    if let (Some(a), Some(b)) = (given("SERVER"), given("OTHER")) {
        let spec = |s: String| RemoteSpec::parse(&s).unwrap().unwrap();
        shared(&spec(format!("{a}|m"))).unwrap();
        shared(&spec(format!("{a}|m"))).unwrap();
        shared(&spec(format!("{a}|m2"))).unwrap();
        let second = shared(&spec(format!("{b}|m")));
        if std::env::var("LEMMATA_REMOTE_API_KEY").is_ok() {
            let error = second.unwrap_err().to_string();
            assert!(
                error.contains("would go to both") && !error.contains(KEY),
                "{error}"
            );
        } else {
            second.unwrap();
        }
        return;
    }
    let a = Server::raw(|_| reply(200, connected("m")));
    let b = Server::raw(|_| reply(200, connected("m")));
    let vars = [("SERVER", a.url.as_str()), ("OTHER", b.url.as_str())];
    let with_key = [&vars[..], &[("LEMMATA_REMOTE_API_KEY", KEY)]].concat();
    again("one_key_does_not_go_to_two_servers", &with_key);
    assert_eq!(
        (a.requests().len(), b.requests().len()),
        (2, 0),
        "one connection per spec"
    );
    again("one_key_does_not_go_to_two_servers", &vars);
    assert_eq!(b.requests().len(), 1);
}

// --- failures ----------------------------------------------------------------------------------

#[test]
fn only_errors_that_can_pass_are_sent_again() {
    // Overloaded, then cut off in the middle, then right.
    let tries = AtomicUsize::new(0);
    let server = Server::start(move |_| match tries.fetch_add(1, SeqCst) {
        0 => with_header(reply(529, ""), "Retry-After", "0"),
        1 => Reply {
            cut: Some(20),
            ..reply(200, good())
        },
        _ => reply(200, good()),
    });
    let start = Instant::now();
    connect(&server).ask("x", &questions()).unwrap();
    assert_eq!(server.asked(), 3);
    assert!(
        start.elapsed() >= Duration::from_millis(1500),
        "`Retry-After: 0` does not take the wait away"
    );

    for (status, times) in [(400, 1), (404, 1), (413, 1), (422, 1), (501, 1), (503, 4)] {
        let server = Server::start(move |_| reply(status, ""));
        let error = connect(&server).ask("x", &questions()).unwrap_err();
        assert!(
            format!("{error:#}").contains(&format!("HTTP {status}")),
            "{error:#}"
        );
        assert_eq!(server.asked(), times, "HTTP {status}");
    }

    // Nobody waits an hour for an answer, and asking sooner is not what the server wants.
    let server = Server::start(|_| with_header(reply(429, ""), "Retry-After", "3600"));
    let error = format!("{:#}", connect(&server).ask("x", &questions()).unwrap_err());
    assert!(error.contains("asks to wait 3600s"), "{error}");
    assert!(error.contains("--remote-concurrency"), "{error}");
    assert_eq!(server.asked(), 1);
}

#[test]
fn a_failed_batch_keeps_the_answers_that_came() {
    let running = Arc::new((AtomicUsize::new(0), AtomicUsize::new(0)));
    let seen = running.clone();
    let server = Server::start(move |r| {
        seen.1.fetch_max(seen.0.fetch_add(1, SeqCst) + 1, SeqCst);
        std::thread::sleep(Duration::from_millis(20));
        seen.0.fetch_sub(1, SeqCst);
        let n: usize = r.body["state"].as_str().unwrap().parse().unwrap();
        match n {
            12 => reply(400, json!({"detail": "no"})),
            n => {
                let noul = n as f64 / 100.0;
                reply(
                    200,
                    json!({"answers": {"q": {"type": "noul", "noul": noul}}, "model": "m"}),
                )
            }
        }
    });
    let options = RemoteOptions {
        concurrency: 3,
        ..Default::default()
    };
    let client = connect_with(&format!("{}|m", server.url), None, &options).unwrap();
    let one = BTreeMap::from([("q".to_string(), Question::new_noul("?"))]);
    let texts: Vec<String> = (0..40).map(|n| n.to_string()).collect();

    let whole = client.ask_batch(&texts[..12], &one);
    for (n, got) in whole.iter().enumerate() {
        assert_eq!(
            got.as_ref().unwrap().probabilities["q"][1],
            n as f64 / 100.0
        );
    }
    assert_eq!(running.1.load(SeqCst), 3, "three requests at the same time");

    let before = server.asked();
    let got = client.ask_batch(&texts, &one);
    let sent = server.asked() - before;
    assert_eq!(got.len(), 40);
    assert!(
        got[..12].iter().all(Result::is_ok),
        "they were sent before the bad one"
    );
    assert!(
        got[12]
            .as_ref()
            .unwrap_err()
            .to_string()
            .contains("HTTP 400")
    );
    // On a busy machine, the other two callers send a few more before the failed one is seen.
    assert!(
        (13..40).contains(&sent),
        "the failure did not stop the batch"
    );
    let kept = got.iter().filter(|r| r.is_ok()).count();
    assert_eq!(kept, sent - 1);
    let last = got[39].as_ref().unwrap_err().to_string();
    assert!(last.contains("Not sent"), "{last}");

    // The limit holds for callers with threads of their own.
    running.1.store(0, SeqCst);
    std::thread::scope(|scope| {
        for text in &texts[..12] {
            scope.spawn(|| client.ask(text, &one).unwrap());
        }
    });
    assert_eq!(running.1.load(SeqCst), 3, "three requests at the same time");
}

// --- the identity ------------------------------------------------------------------------------

#[test]
fn an_identity_changes_with_all_that_a_server_shows_of_its_model() {
    let reported = Arc::new(Mutex::new("m".to_string()));
    let served = reported.clone();
    let server = Server::raw(move |r| {
        let name = served.lock().unwrap().clone();
        if is_first(r) {
            return reply(200, connected(&name));
        }
        let mut body = good();
        body["model"] = json!(name);
        reply(200, body)
    });
    let options = RemoteOptions::default();
    let id = |rest: &str| {
        let client = connect_with(&format!("{}{rest}", server.url), None, &options).unwrap();
        client.identity().clone()
    };
    let plain = id("|m");
    let hash = plain.to_string()["remote:".len()..][..12].to_string();
    assert!(hash.bytes().all(|b| b.is_ascii_hexdigit()));
    assert_eq!(plain.to_string(), format!("remote:{hash}:m:unverified"));
    // Nothing would show other weights under this name, so only a stated revision pins it.
    let pins = |spec: &str| RemoteSpec::parse(spec).unwrap().unwrap().is_pinned();
    assert!(!pins("http://127.0.0.1|m") && pins("http://127.0.0.1|m|4f2a91c"));

    // Other spellings of the same address.
    for same in ["/|m", "/v1|m", "/v1/|m", "/v1/systemone|m"] {
        assert_eq!(id(same), plain, "{same}");
    }
    let pinned = id("|m|4f2a91c");
    assert_eq!(pinned.to_string(), format!("remote:{hash}:m:4f2a91c"));
    assert_ne!(id("/other|m").to_string(), plain.to_string());

    // The server moves the name to another model: a new identity, and an error during a run.
    let client = connect_with(&format!("{}|m", server.url), None, &options).unwrap();
    client.ask("x", &questions()).unwrap();
    *reported.lock().unwrap() = "m-2 <b>".to_string();
    let error = format!("{:#}", client.ask("x", &questions()).unwrap_err());
    assert!(
        error.contains("Its replies named m, and now m-2__b_"),
        "{error}"
    );
    assert_eq!(
        id("|m").to_string(),
        format!("remote:{hash}:m=m-2__b_:unverified")
    );
}

#[test]
fn a_spec_that_could_leak_or_mislead_is_refused() {
    for url in [
        "https://user:hunter2@h.example",
        "https://hunter2@h.example",
        "https://h.example?key=hunter2",
        "https://h.example/#hunter2",
        "https://h.example:hunter2",
        "https://h.example:99999",
        "https://",
        "http:// h.example",
    ] {
        let error = format!("{:#}", RemoteSpec::parse(&format!("{url}|m")).unwrap_err());
        assert!(!error.contains("hunter2"), "{error}");
        assert!(
            error.contains("http(s)://host[:port][/path]"),
            "{url}: {error}"
        );
    }
    for spec in [
        "https://h.example",
        "https://h.example|",
        "https://h.example|a b",
        "https://h.example|a=b",
        "https://h.example|m+runs/ft/artifacts",
    ] {
        let error = RemoteSpec::parse(spec).unwrap_err().to_string();
        assert!(error.contains("Name the model"), "{spec}: {error}");
    }
    for revision in ["", "unverified", "a:b", "a|b", "a b"] {
        let error = RemoteSpec::parse(&format!("https://h.example|m|{revision}")).unwrap_err();
        assert!(
            error.to_string().contains("revision"),
            "{revision}: {error}"
        );
    }
    for local in ["english", "hf:org/model", "models/laya", "C:/models/x", ""] {
        assert_eq!(RemoteSpec::parse(local).unwrap(), None, "{local}");
    }
    let spec = |s: &str| RemoteSpec::parse(s).unwrap().unwrap();
    let one = spec("HTTPS://H.Example:443/api/v1/|org/model:tag|v1.2");
    assert_eq!(one.to_string(), "https://h.example/api|org/model:tag|v1.2");
    assert_eq!(spec(&one.to_string()), one);
}
