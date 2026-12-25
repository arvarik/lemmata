//! The commands with a model on a server (`-c 'http://host:port|model'`), against a mock server on
//! 127.0.0.1. `remote_systemone_test.rs` covers the client.

use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};

/// A System One server and a directory for the commands that use it.
struct World {
    url: String,
    dir: PathBuf,
    server: Arc<Mutex<State>>,
}

struct State {
    /// The model that the server names in its replies, when it is not the one asked for.
    reported: Option<String>,
    /// Refuse the texts that hold this word.
    refuse: &'static str,
    /// The texts that lemmata asked about, without the fixed first question of a connection.
    texts: Vec<String>,
    connections: usize,
}

impl World {
    /// Items `i0`, `i1`, ... with `texts`, labelled by the word that each one holds.
    fn new(name: &str, texts: &[&str]) -> Self {
        let dir = std::env::temp_dir().join(format!("lemmata_rc_{name}_{}", std::process::id()));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        let schema = json!({
            "team": {"type": "choice", "instructions": "Which team?",
                "criteria": {"billing": "Money", "tech": "Faults", "sales": "Orders"}},
            "urgent": {"type": "noul", "instructions": "Is it urgent?"}
        });
        std::fs::write(dir.join("schema.json"), schema.to_string()).unwrap();
        let rows = texts.iter().enumerate().map(|(i, text)| {
            let labels = json!({"team": team(text), "urgent": text.contains("now")});
            json!({"id": format!("i{i}"), "state": text, "ground_truth": labels}).to_string() + "\n"
        });
        std::fs::write(dir.join("items.jsonl"), rows.collect::<String>()).unwrap();
        // Files of no model: a folder with this name must change no answer and stop no command.
        let stray = dir.join("models/remote");
        std::fs::create_dir_all(&stray).unwrap();
        let buckets = json!({"choice:3-5": 4.0, "noul:2": 4.0});
        let calibration = json!({"checkpoint": "x", "temperature": 4.0,
            "temperature_by_options": buckets, "cost_weights": {"tech": 50.0},
            "loss_function": "nll", "metadata": {"dataset": "x", "samples_evaluated": 9,
                "calibrated_at": "x"}});
        for (file, text) in [
            ("lemmata_calibration.json", calibration.to_string()),
            (
                "rl_agent_config.json",
                json!({"temperature_by_options": buckets}).to_string(),
            ),
            ("training_manifest.json", "{}".to_string()),
        ] {
            std::fs::write(stray.join(file), text).unwrap();
        }

        let server = Arc::new(Mutex::new(State {
            reported: None,
            refuse: "\0",
            texts: Vec::new(),
            connections: 0,
        }));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let state = server.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let state = state.clone();
                std::thread::spawn(move || serve(stream, &state));
            }
        });
        Self { url, dir, server }
    }

    /// Exit code, stdout, and stderr of `lemmata <args>`. `@` in an argument is the server's URL.
    fn run(&self, args: &str) -> (i32, String, String) {
        let out = Command::new(env!("CARGO_BIN_EXE_lemmata"))
            .args(args.split_whitespace().map(|a| a.replace('@', &self.url)))
            .current_dir(&self.dir)
            .env("LEMMATA_CACHE_DIR", self.dir.join("cache"))
            .env("LEMMATA_ATTEST_KEY", "receipt-key")
            .env_remove("LEMMATA_BACKEND")
            .env_remove("LEMMATA_REMOTE_API_KEY")
            .output()
            .unwrap();
        let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
        let code = out.status.code().unwrap();
        (code, text(&out.stdout), text(&out.stderr))
    }

    fn ok(&self, args: &str) -> (String, String) {
        let (code, stdout, stderr) = self.run(args);
        assert_eq!(code, 0, "{args}: {stderr}");
        (stdout, stderr)
    }

    fn fails(&self, args: &str, why: &str) {
        let (code, _, stderr) = self.run(args);
        assert!(code == 1 && stderr.contains(why), "{args}: {code} {stderr}");
    }

    fn json(&self, file: &str) -> Value {
        serde_json::from_slice(&std::fs::read(self.dir.join(file)).unwrap()).unwrap()
    }

    /// The texts asked about since the last call.
    fn asked(&self) -> usize {
        std::mem::take(&mut self.server.lock().unwrap().texts).len()
    }
}

impl Drop for World {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

fn team(text: &str) -> &'static str {
    let teams = ["billing", "tech", "sales"];
    teams.into_iter().find(|t| text.contains(t)).unwrap()
}

fn serve(mut stream: TcpStream, state: &Mutex<State>) {
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut size = 0;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
            break;
        }
        if let Some(n) = line.to_lowercase().strip_prefix("content-length:") {
            size = n.trim().parse().unwrap();
        }
    }
    let mut body = vec![0; size];
    reader.read_exact(&mut body).unwrap();
    let body: Value = serde_json::from_slice(&body).unwrap();
    let text = body["state"].as_str().unwrap();
    let mut state = state.lock().unwrap();
    let questions = body["questions"].as_object().unwrap();
    match questions.contains_key("check") {
        true => state.connections += 1,
        false => state.texts.push(text.to_string()),
    }
    let (status, reply) = if text.contains(state.refuse) {
        (400, json!({"detail": "this text is refused"}))
    } else {
        let answers: serde_json::Map<String, Value> = questions
            .iter()
            .map(|(id, q)| {
                let yes = if text.contains("now") { 0.9 } else { 0.25 };
                let abstain = text.contains("hard") && body["model"] != "a";
                let answer = match q["type"].as_str().unwrap() {
                    // Model `silent` never says whether it would rather not decide.
                    "noul" if body["model"] == "silent" => json!({"type": "noul", "noul": yes}),
                    "noul" => json!({"type": "noul", "noul": yes, "abstain": abstain}),
                    _ => {
                        let options = q["criteria"].as_object().unwrap();
                        let named = options.keys().find(|o| text.contains(o.as_str()));
                        // Model `b` is right less often.
                        let wrong = body["model"] == "b" && text.contains("hard");
                        let best = if wrong {
                            "sales"
                        } else {
                            named.map_or("abstain", |o| o)
                        };
                        let rest = 0.3 / (options.len() - 1) as f64;
                        let p = |t: &str| if t == best { 0.7 } else { rest };
                        let p: serde_json::Map<String, Value> =
                            options.keys().map(|t| (t.clone(), json!(p(t)))).collect();
                        let mut answer =
                            json!({"type": "choice", "choice": best, "probabilities": p});
                        if text.contains("unsure") {
                            answer["abstain"] = json!(true);
                        }
                        answer
                    }
                };
                (id.clone(), answer)
            })
            .collect();
        let model = state
            .reported
            .clone()
            .map_or(body["model"].clone(), Value::from);
        let usage = json!({"input_tokens": 7});
        (
            200,
            json!({"model": model, "answers": answers, "usage": usage}),
        )
    };
    let reply = reply.to_string();
    let _ = write!(
        stream,
        "HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
        reply.len()
    );
}

const TEXTS: [&str; 8] = [
    "billing 0 now",
    "tech 1",
    "sales 2",
    "billing 3 hard",
    "tech 4 now",
    "sales 5",
    "billing 6 now hard",
    "tech 7",
];
const CLASSIFY: &str = "classify --file items.jsonl --schema schema.json --format json";
const LABELLED: &str = "--file items.jsonl --schema schema.json";

#[test]
fn classify_keeps_the_probabilities_of_the_server_and_names_it() {
    let w = World::new("classify", &TEXTS);
    let (out, _) = w.ok(&format!("{CLASSIFY} -c @|org/m"));
    let rows: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(rows.as_array().unwrap().len(), 8);
    let first = &rows[0][1];
    let model = first["model"].as_str().unwrap();
    assert!(
        model.starts_with("remote:") && model.ends_with(":org/m:unverified"),
        "{model}"
    );
    assert!(
        !out.contains("127.0.0.1"),
        "the server's address is not recorded"
    );
    let team = &first["answers"]["team"];
    assert_eq!(team["choice"], "billing");
    assert_eq!(
        team["probabilities"],
        json!({"billing": 0.7, "sales": 0.15, "tech": 0.15})
    );
    assert_eq!(first["answers"]["urgent"]["noul"], 0.9);
    assert!(
        team.get("logits").is_none_or(Value::is_null),
        "a server sends no logits"
    );
    assert_eq!(first["input_tokens"], 7);
    let escalated = |row: usize| {
        let answer = &rows[row][1]["answers"]["urgent"];
        assert_eq!(
            answer["abstained"] == true,
            answer["act_probability"] == 1.0
        );
        answer["act_probability"] == 1.0
    };
    assert!(
        escalated(3) && !escalated(0),
        "the server would rather not decide i3"
    );
    assert_eq!(w.asked(), 8, "one request per item, with both questions");

    let (out, _) = w.ok(&format!("{CLASSIFY} -c @|org/m --temperature 2"));
    let rows: Value = serde_json::from_str(&out).unwrap();
    let p = rows[0][1]["answers"]["team"]["probabilities"]["billing"]
        .as_f64()
        .unwrap();
    let want = 0.7f64.sqrt() / (0.7f64.sqrt() + 2.0 * 0.15f64.sqrt());
    assert!((p - want).abs() < 1e-4, "{p}, and not {want}");
}

/// A taxonomy asks the server one question per node. The server abstains there by the option
/// `abstain`, or by a flag of its own, and both send the item to a person.
#[test]
fn a_server_answers_the_nodes_of_a_taxonomy_and_abstains_there() {
    let w = World::new("taxonomy", &[]);
    let node = |options: Value| json!({"type": "choice", "instructions": "Which?", "criteria": options, "allow_abstain": true});
    let tree = json!({
        "coarse": node(json!(["billing", "tech"])),
        "branches": {"billing": node(json!(["refund", "invoice"]))},
    });
    std::fs::write(w.dir.join("tree.json"), tree.to_string()).unwrap();
    let rows = [
        ("billing refund", "billing/refund"),
        ("tech", "tech"),
        ("billing", "billing/abstain"),
        ("hello", "abstain"),
        ("unsure billing invoice", "billing/invoice"),
    ];
    let lines = rows.map(|(text, label)| json!({"text": text, "label": label}).to_string() + "\n");
    std::fs::write(w.dir.join("rows.jsonl"), lines.concat()).unwrap();

    let from = "-s tree.json -f rows.jsonl -c @|m --path-threshold 0";
    let (out, _) = w.ok(&format!("taxonomy run {from} --format jsonl"));
    let routed: Vec<Value> = out
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let paths = routed.iter().map(|r| {
        let path = r["path"].as_array().unwrap().iter();
        path.map(|l| l.as_str().unwrap())
            .collect::<Vec<_>>()
            .join("/")
    });
    assert!(paths.eq(rows.map(|(_, label)| label)), "{out}");
    let escalated: Vec<_> = routed.iter().map(|r| r["escalated"] == true).collect();
    assert_eq!(escalated, [false, false, true, true, true], "{out}");

    let (out, _) = w.ok(&format!("taxonomy eval {from} --json"));
    let report: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(report["abstain_rate"], 0.6);
    assert_eq!(report["taxonomy"]["hierarchical_f1"], 1.0);
    // The same nodes as ordinary questions.
    let (out, _) = w.ok("defer run -s tree.json -f rows.jsonl -c @|m --risk-threshold 1");
    let kept = out.matches("System 1").count();
    assert_eq!(kept, 2, "{out}");
}

/// A server that does not send `abstain` does not look like a model that always decides.
#[test]
fn a_server_without_an_abstain_signal_has_no_abstain_rate() {
    let w = World::new("silent", &TEXTS);
    let schema = json!({
        "urgent": {"type": "noul", "instructions": "Is it urgent?", "allow_abstain": true}
    });
    std::fs::write(w.dir.join("schema.json"), schema.to_string()).unwrap();
    let mut seen = Vec::new();
    for model in ["silent", "a", "m"] {
        let (out, _) = w.ok(&format!("eval {LABELLED} -c @|{model} --json"));
        let report: Value = serde_json::from_str(&out).unwrap();
        let (out, _) = w.ok(&format!("{CLASSIFY} -c @|{model}"));
        let rows: Value = serde_json::from_str(&out).unwrap();
        let defer = format!("defer run {LABELLED} --risk-threshold 1 -c @|{model}");
        let (_, said) = w.ok(&defer);
        seen.push((
            report["abstain_rate"].clone(),
            rows[0][1]["answers"]["urgent"]["abstained"].clone(),
            said.contains("The model abstained on"),
        ));
    }
    let (none, no) = (Value::Null, json!(false));
    let want = [
        (none.clone(), none, false),
        (json!(0.0), no.clone(), true),
        (json!(0.25), no, true),
    ];
    assert_eq!(seen, want);
}

#[test]
fn decisions_are_reused_only_for_a_stated_revision() {
    let w = World::new("cache", &TEXTS);
    let run = |spec: &str| {
        let (_, said) = w.ok(&format!("{CLASSIFY} --cache -c {spec}"));
        (w.asked(), said)
    };
    let (asked, said) = run("@|m");
    assert!(
        asked == 8 && said.contains("Decisions are not saved"),
        "{said}"
    );
    assert_eq!(run("@|m").0, 8, "nobody knows that it is the same model");
    assert!(!w.dir.join("cache").exists());

    assert_eq!(run("@|m|rev1").0, 8);
    assert_eq!(
        run("@|m|rev1").0,
        0,
        "the user says that it is the same model"
    );
    assert_eq!(run("@|m|rev2").0, 8);
    w.server.lock().unwrap().reported = Some("m-new".into());
    assert_eq!(
        run("@|m|rev1").0,
        8,
        "the server says that it is another model"
    );
}

#[test]
fn a_failure_keeps_the_answers_that_came() {
    let mut texts = TEXTS;
    texts[5] = "sales 5 REFUSED";
    let w = World::new("partial", &texts);
    w.server.lock().unwrap().refuse = "REFUSED";
    let run = format!("{CLASSIFY} --cache --remote-concurrency 1 --receipts log.jsonl -c @|m|rev1");
    let (code, out, said) = w.run(&run);
    assert_eq!(code, 1);
    assert!(
        said.contains("3 of 8 items have no answer") && said.contains("Item 'i5'"),
        "{said}"
    );
    let rows: Value = serde_json::from_str(&out).unwrap();
    let ids: Vec<&Value> = rows.as_array().unwrap().iter().map(|row| &row[0]).collect();
    assert_eq!(ids, ["i0", "i1", "i2", "i3", "i4"]);
    assert_eq!(w.asked(), 6);
    assert_eq!(
        std::fs::read_to_string(w.dir.join("log.jsonl"))
            .unwrap()
            .lines()
            .count(),
        5
    );

    w.server.lock().unwrap().refuse = "\0";
    let (out, _) = w.ok(&run);
    assert_eq!(serde_json::from_str::<Vec<Value>>(&out).unwrap().len(), 8);
    assert_eq!(w.asked(), 3, "only the items without an answer");
    // `eval` measures all the items, or none.
    w.server.lock().unwrap().refuse = "REFUSED";
    w.fails(&format!("eval -c @|m {LABELLED}"), "Item 'i5'");
    w.fails(
        "calibrate --val-data items.jsonl --schema schema.json -c @|m --export-config cal.json",
        "Item 'i5'",
    );
}

#[test]
fn files_name_the_model_on_the_server() {
    let texts: Vec<String> = (0..60).map(|i| format!("{} {i}", TEXTS[i % 8])).collect();
    let w = World::new(
        "files",
        &texts.iter().map(String::as_str).collect::<Vec<_>>(),
    );
    let named = |v: &Value| {
        let name = v.as_str().unwrap();
        assert!(
            name.starts_with("remote:") && name.ends_with(":m:unverified"),
            "{name}"
        );
    };
    let (out, _) = w.ok(&format!("eval -c @|m --json {LABELLED}"));
    assert!(
        out.contains(":m:unverified") && !out.contains("127.0.0.1"),
        "{out}"
    );

    w.asked();
    w.ok("calibrate --val-data items.jsonl --schema schema.json -c @|m --export-config cal.json");
    // One request per item, as `classify` asks: a joint model answers the questions together.
    assert_eq!(w.asked(), 60);
    let cal = w.json("cal.json");
    named(&cal["checkpoint"]);
    assert!(
        !cal["temperature_by_options"]
            .as_object()
            .unwrap()
            .is_empty()
    );
    let calibrated = format!("{CLASSIFY} -c @|m --config cal.json");
    assert!(!w.ok(&calibrated).1.contains("was fitted for"));
    w.fails(
        "calibrate --val-data items.jsonl --schema schema.json -c @|m --persist-to-model",
        "--export-config",
    );

    w.ok(&format!(
        "conformal fit -c @|m --alpha 0.1 --output sets.json {LABELLED}"
    ));
    named(&w.json("sets.json")["model"]);
    let (out, _) = w.ok(&format!(
        "conformal eval -c @|m --profile sets.json --allow-leakage --json {LABELLED}"
    ));
    let report: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(report["questions"]["team"]["labelled_items"], 60, "{out}");
    let predict = "conformal predict -c @|m --profile sets.json --file items.jsonl";
    w.ok(predict);

    let fit = "defer fit --target-accuracy 0.8 --export-policy policy.json";
    w.ok(&format!("{fit} -c @|m {LABELLED}"));
    named(&w.json("policy.json")["checkpoint"]);
    let run = "defer run --file items.jsonl --schema schema.json --policy policy.json -c @|m";
    assert!(!w.ok(run).1.contains("was fitted for"));
    w.server.lock().unwrap().reported = Some("m-new".into());
    assert!(
        w.ok(run).1.contains("was fitted for"),
        "another model is behind the name"
    );
    assert!(w.ok(&calibrated).1.contains("was fitted for"));
    w.fails(predict, "was fitted with remote:");
    w.server.lock().unwrap().reported = None;

    w.ok(&format!("{CLASSIFY} -c @|m --receipts log.jsonl"));
    w.ok("attest verify --receipt-log log.jsonl");
    let log = std::fs::read_to_string(w.dir.join("log.jsonl")).unwrap();
    let receipt: Value = serde_json::from_str(log.lines().next().unwrap()).unwrap();
    named(&receipt["model_id"]);
    assert_eq!(receipt["weight_provenance"], "remote_unverified");
    let without = log.replacen(r#""weight_provenance":"remote_unverified","#, "", 1);
    assert_ne!(log, without);
    std::fs::write(w.dir.join("log.jsonl"), without).unwrap();
    let (code, out, _) = w.run("attest verify --receipt-log log.jsonl");
    assert_ne!(code, 0, "the signature covers the provenance: {out}");
}

// On a machine with a GPU, `bench` scored the items again to look at the memory, which a server
// bills, and it named the memory of this machine.
#[test]
fn a_timed_run_asks_each_item_once_per_pass() {
    let w = World::new("timed", &TEXTS);
    for mode in ["sequential", "batched"] {
        let (out, _) = w.ok(&format!(
            "bench -c @|m --mode {mode} --warmup 0 --iterations 2 --json {LABELLED}"
        ));
        assert_eq!(w.asked(), 1 + 2 * 8, "one before the first pass");
        let report: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(report["device"], "a server");
        assert_eq!(report["total_items"], 16);
        for unknown in ["gpu_batch", "peak_rss_mib", "peak_vram_mib"] {
            assert!(report[unknown].is_null(), "{unknown}: {report}");
        }
    }
    let (out, said) = w.ok(&format!(
        "eval -c @|m --warmup 0 --iterations 1 --format json {LABELLED}"
    ));
    assert_eq!(w.asked(), 1 + 8);
    assert!(said.contains("Device: a server"), "{said}");
    assert!(out.contains(":m:unverified"), "{out}");
}

#[test]
fn compare_and_ensemble_take_two_models_of_a_server() {
    let texts: Vec<String> = (0..40).map(|i| format!("{} {i}", TEXTS[i % 8])).collect();
    let w = World::new("two", &texts.iter().map(String::as_str).collect::<Vec<_>>());
    let paired = format!("compare --paired --json {LABELLED}");
    let (out, _) = w.ok(&format!("{paired} --base @|b --candidate @|a"));
    assert!(
        out.contains(":a:unverified") && out.contains(":b:unverified"),
        "{out}"
    );
    assert!(!out.contains("127.0.0.1"), "{out}");
    let checked = &serde_json::from_str::<Value>(&out).unwrap()["provenance"];
    assert_eq!(
        checked["verified"], false,
        "nobody can check a server's model"
    );
    let warnings = checked["warnings"].as_array().unwrap();
    assert_eq!(warnings.len(), 2, "one for each model: {checked}");
    w.fails(&format!("{paired} --candidate @|a"), "--base");
    let (out, _) = w.ok(&format!("compare --checkpoints @|a,@|b --json {LABELLED}"));
    assert!(
        out.contains(":a:unverified") && out.contains(":b:unverified"),
        "{out}"
    );

    w.ok(&format!(
        "ensemble --checkpoints @|a,@|b --export-ensemble e.json {LABELLED}"
    ));
    w.asked();
    let (out, said) = w.ok(&format!(
        "{CLASSIFY} --cache --ensemble e.json --remote-allow-in-files --receipts log.jsonl"
    ));
    let rows: Value = serde_json::from_str(&out).unwrap();
    let answer = &rows[3][1]["answers"]["team"]["probabilities"];
    assert_eq!(
        answer["billing"], 0.425,
        "the mean of 0.7 from `a` and 0.15 from `b`"
    );
    let model = rows[0][1]["model"].as_str().unwrap();
    assert!(
        model.starts_with("ensemble:") && model.ends_with("+remote"),
        "{model}"
    );
    assert_eq!(w.asked(), 80, "both members");
    assert!(said.contains("Decisions are not saved"), "{said}");
    let log = std::fs::read_to_string(w.dir.join("log.jsonl")).unwrap();
    assert!(log.contains("remote_unverified"));

    // `b` would rather not decide i3. That counts while `b` has a weight.
    let undecided = |rows: &Value, row: usize| {
        let answer = &rows[row][1]["answers"]["urgent"];
        assert_eq!(
            answer["abstained"] == true,
            answer["act_probability"] == 1.0
        );
        answer["abstained"] == true
    };
    assert!(undecided(&rows, 3) && !undecided(&rows, 0), "{out}");
    let mut file = w.json("e.json");
    file["weights"] = json!([1.0, 0.0]);
    std::fs::write(w.dir.join("e.json"), file.to_string()).unwrap();
    let (out, _) = w.ok(&format!(
        "{CLASSIFY} --ensemble e.json --remote-allow-in-files"
    ));
    let rows: Value = serde_json::from_str(&out).unwrap();
    assert!(!undecided(&rows, 3), "{out}");
}

#[test]
fn what_a_server_cannot_do_is_refused() {
    let w = World::new("refused", &TEXTS);
    w.fails(
        &format!("{CLASSIFY} -c @|m --multi-label"),
        "one noul question per label",
    );
    for flag in ["--chunk-strategy head-tail", "--hypothesis-template {}"] {
        w.fails(
            &format!("{CLASSIFY} -c @|m {flag}"),
            "words and cuts the input itself",
        );
    }
    w.fails(
        &format!("{CLASSIFY} -c @|m --adapter runs/x"),
        "--adapter needs the weights",
    );
    w.fails(
        &format!("ood fit --question team --output ood.json -c @|m {LABELLED}"),
        "A model on a server sends neither",
    );
    w.fails(
        &format!("dataset doctor -c @|m {LABELLED}"),
        "is on a server, and this needs the weights",
    );
    w.fails(
        "explain billing --schema schema.json -c http://user:pass@h|m",
        "no user, password",
    );
    assert_eq!(w.asked(), 0, "no text left this machine");
}

#[test]
fn a_file_does_not_choose_who_gets_the_texts() {
    let w = World::new("untrusted", &TEXTS);
    // Not even a server on this machine: every user of it can listen on a port, and the first
    // request already carries the API key.
    for server in ["https://models.example", &w.url] {
        let member = json!({"version": 1, "members": [format!("{server}|m")],
            "member_ids": ["x"], "weights": [1.0], "disagreement_threshold": 0.1});
        std::fs::write(w.dir.join("e.json"), member.to_string()).unwrap();
        w.fails(
            &format!("{CLASSIFY} --ensemble e.json"),
            "--remote-allow-in-files",
        );
    }

    // A downloaded model that names a model of the server as its base. `compare --paired`
    // compares a candidate with its base when there is no --base.
    let model = w.dir.join("downloaded");
    let base = json!({"base_model_name_or_path": format!("{}|m", w.url)}).to_string();
    std::fs::create_dir(&model).unwrap();
    for (file, text) in [
        ("rl_agent_config.json", "{}"),
        ("model.safetensors", "weights"),
        ("adapter_config.json", &base),
    ] {
        std::fs::write(model.join(file), text).unwrap();
    }
    w.fails(
        &format!("compare --paired --candidate downloaded {LABELLED}"),
        "is on a server, and this needs the weights",
    );
    assert_eq!(w.server.lock().unwrap().connections, 0);
    assert_eq!(w.asked(), 0);
}

#[test]
fn a_climb_ranks_and_pools_models_on_a_server() {
    // Each text has words of its own: `dataset split` keeps near duplicates together, and it does
    // not tell numbers apart.
    let word = |n: usize| -> String {
        let n = n * 0x9E37_79B1 % (1 << 32);
        let letter = |i| char::from(b'a' + (n / 26usize.pow(i) % 26) as u8);
        (0..6).map(letter).collect()
    };
    let own = |i: usize| (0..8).map(|k| word(i * 8 + k)).collect::<Vec<_>>();
    let texts: Vec<String> = (0..80)
        .map(|i| format!("{} {}", TEXTS[i % 8], own(i).join(" ")))
        .collect();
    let w = World::new(
        "climb",
        &texts.iter().map(String::as_str).collect::<Vec<_>>(),
    );
    w.ok(&format!(
        "dataset split --out-dir splits --seed 7 {LABELLED}"
    ));
    let plan = |server: Option<&str>| {
        let eval = |id: &str| server.map_or("english".into(), |url| format!("{url}|{id}"));
        let model = |id: &str| json!({"id": id, "eval": eval(id)});
        let rates = json!({"gpu_hourly_usd": 1.0, "system2_cost_per_call_usd": 0.005,
            "system2_accuracy": 0.98});
        let plan = json!({"version": 1, "split_dir": "splits", "schema": "schema.json",
            "ledger": "runs/ledger.jsonl", "rates": rates, "stages": [
                {"name": "zs", "candidates": [model("a"), model("b")]},
                {"name": "pool", "ensemble_top_k": 2}]});
        std::fs::write(w.dir.join("climb.json"), plan.to_string()).unwrap();
    };
    plan(Some(&w.url));
    w.fails("climb run", "climb.json names the server");
    assert_eq!(w.server.lock().unwrap().connections, 0);
    w.ok("climb run --remote-allow-in-files");
    let path = w.dir.join("runs/ledger.jsonl");
    let rows = || -> Vec<Value> {
        let ledger = std::fs::read_to_string(&path).unwrap();
        let rows = ledger.lines().map(|row| serde_json::from_str(row).unwrap());
        rows.collect()
    };
    let ids: Vec<String> = rows()
        .iter()
        .map(|row| row["run_id"].as_str().unwrap().to_string())
        .collect();
    assert!(
        ids.len() == 3 && ids[2].starts_with("ensemble_top2"),
        "{ids:?}"
    );
    let finalize = format!(
        "climb finalize --test splits/test.jsonl --run {} --baseline {}",
        ids[0], ids[1]
    );

    // Nor may the ledger choose who gets the test split.
    plan(None);
    let connections = w.server.lock().unwrap().connections;
    w.fails(&finalize, "ledger.jsonl names the server");
    assert_eq!(w.server.lock().unwrap().connections, connections);
    w.ok(&format!("{finalize} --remote-allow-in-files"));
    assert_eq!(
        rows()[3]["locked_test_verified_clean"],
        false,
        "nobody can check what a server's model was trained on"
    );
}
