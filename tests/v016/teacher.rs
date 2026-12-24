//! v0.1.6 regressions: teacher. teacher.py runs under plain `python3`, with a stand-in for the
//! `anthropic` package that answers from a script: no network, no credentials. They skip without
//! `python3`.
#![cfg(unix)]

use lemmata::teacher::label::{LabelOptions, LabelSummary, Teacher, run};
use serde_json::{Value, json};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Output};

const SCHEMA: &str = r#"{"dept": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "money", "technical": "bugs"}}, "escalate": {"type": "noul", "instructions": "Escalate?"}}"#;
const BILLING: &str = r#"{"labels": {"dept": "billing", "escalate": "false"}}"#;

/// `anthropic`, as teacher.py uses it: `script.json` maps an item's text to the reply's text, or
/// to the error the real package raises: one with an HTTP status, or, with none, a lost connection.
/// It answers any other item: teacher.py asks about one of its own when an item is refused. Logs the
/// text of every item it is asked about.
const ANTHROPIC_PY: &str = r#"import json, os
from types import SimpleNamespace as Obj

HERE = os.path.dirname(os.path.abspath(__file__))


class APIStatusError(Exception):
    def __init__(self, status, message):
        super().__init__(f"Error code: {status} - {message}")
        self.status_code = status
        self.response = Obj(headers={})


class APIConnectionError(Exception):
    pass


class Anthropic:
    def __init__(self, **options):
        self.messages = self

    def create(self, **request):
        prompt = request["messages"][0]["content"]
        with open(os.path.join(HERE, "script.json")) as f:
            replies = [(t, r) for t, r in json.load(f).items() if t in prompt]
        text, reply = (replies or [("another item", '{"labels": {"thanks": "true"}}')])[0]
        with open(os.path.join(HERE, "asked.txt"), "a") as log:
            log.write(text + "\n")
        if isinstance(reply, dict):
            if reply["status"] is None:
                raise APIConnectionError(reply["message"])
            raise APIStatusError(reply["status"], reply["message"])
        return Obj(stop_reason="end_turn", content=[Obj(type="text", text=reply)],
                   usage=Obj(input_tokens=1000, output_tokens=100))
"#;

struct Bench {
    dir: PathBuf,
}

impl Bench {
    /// A queue whose items' ids are their texts, and the stand-in packages. `None` without python3.
    fn new(name: &str, items: &[&str]) -> Option<Self> {
        let python = Command::new("python3").arg("--version").output();
        if !python.is_ok_and(|o| o.status.success()) {
            eprintln!("python3 not found: skipping");
            return None;
        }
        let dir = super::tmp(&format!("teacher_{name}"));
        std::fs::write(dir.join("schema.json"), SCHEMA).unwrap();
        let queue: String = items
            .iter()
            .map(|text| format!("{}\n", json!({"id": text, "state": text})))
            .collect();
        std::fs::write(dir.join("queue.jsonl"), queue).unwrap();
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        std::fs::write(dir.join("bin/anthropic.py"), ANTHROPIC_PY).unwrap();
        // A `uv` that runs teacher.py with plain python3: no package is installed or fetched.
        let uv = dir.join("bin/uv");
        std::fs::write(&uv, "#!/bin/sh\nshift\nexec python3 \"$@\"\n").unwrap();
        std::fs::set_permissions(&uv, std::fs::Permissions::from_mode(0o755)).unwrap();
        Some(Self { dir })
    }

    fn script(&self, replies: Value) {
        std::fs::write(self.dir.join("bin/script.json"), replies.to_string()).unwrap();
    }

    fn label(&self, teacher: &str, extra: &[&str]) -> Output {
        let bin = self.dir.join("bin");
        let path = std::env::var("PATH").unwrap();
        Command::new(env!("CARGO_BIN_EXE_lemmata"))
            .current_dir(&self.dir)
            .env("LEMMATA_CACHE_DIR", self.dir.join("cache"))
            .env("PATH", format!("{}:{path}", bin.display()))
            .env("PYTHONPATH", &bin)
            .env("ANTHROPIC_API_KEY", KEY)
            .args(["teacher", "label", "--queue", "queue.jsonl"])
            .args(["--schema", "schema.json", "--output", "labeled.jsonl"])
            // One request at a time, so that the order of the requests is known.
            .args(["--teacher", teacher, "--concurrency", "1"])
            .args(extra)
            .output()
            .unwrap()
    }

    fn lines(&self, file: &str) -> Vec<String> {
        let text = std::fs::read_to_string(self.dir.join(file)).unwrap_or_default();
        text.lines().map(str::to_string).collect()
    }

    fn rows(&self, file: &str) -> Vec<Value> {
        let lines = self.lines(file);
        lines
            .iter()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    /// The labelled rows as (id, department, escalate).
    fn labels(&self) -> Vec<(String, String, bool)> {
        let text = |v: &Value| v.as_str().unwrap().to_string();
        self.rows("labeled.jsonl")
            .iter()
            .map(|r| (&r["id"], &r["ground_truth"]))
            .map(|(id, l)| (text(id), text(&l["dept"]), l["escalate"].as_bool().unwrap()))
            .collect()
    }

    fn summary(&self) -> Value {
        serde_json::from_str(&self.lines("labeled.summary.json").concat()).unwrap()
    }
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

const CLAUDE: &str = "anthropic:claude-haiku-4-5";
const KEY: &str = "not-a-real-key";

/// The labels, the rejected answers, and the journal are files that people share.
#[test]
fn a_key_that_the_provider_repeats_is_neither_printed_nor_written() {
    let Some(b) = Bench::new("repeated_key", &["ticket one", "ticket two"]) else {
        return;
    };
    let refusal =
        |status: u16, text: &str| json!({"status": status, "message": format!("{text}{KEY}")});
    let all = refusal(401, "Invalid token: Bearer ");
    let one = refusal(400, "Your headers: authorization=Bearer ");
    let answer = json!({"labels": {"dept": "billing", "escalate": "false"}, "rationale": KEY});
    let answer = json!(answer.to_string());
    for (first, second, works) in [(&all, &all, false), (&answer, &one, true)] {
        b.script(json!({"ticket one": first, "ticket two": second}));
        let out = b.label(CLAUDE, &[]);
        let (stdout, stderr) = (String::from_utf8_lossy(&out.stdout), stderr(&out));
        assert_eq!(out.status.success(), works, "{stderr}");
        assert!(stderr.contains("Bearer ***"), "{stderr}");
        assert!(
            !stdout.contains(KEY) && !stderr.contains(KEY),
            "{stdout}{stderr}"
        );
        // `bin` holds the script of the stand-in.
        let found = Command::new("grep")
            .args(["-rl", "--exclude-dir=bin", KEY, "."])
            .current_dir(&b.dir)
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&found.stdout), "");
        assert_eq!(found.status.code(), Some(1), "{}", self::stderr(&found));
    }
    let rejected = b.lines("labeled.rejected.jsonl").concat();
    assert!(rejected.contains("authorization=Bearer ***"), "{rejected}");
}

/// The provider got the request and can bill it, though its reply never came.
#[test]
fn a_lost_reply_counts_against_the_budget_of_every_later_run() {
    let Some(b) = Bench::new("lost_reply", &["ticket one"]) else {
        return;
    };
    b.script(json!({"ticket one": {"status": null, "message": "Connection error."}}));
    let cost = || b.summary()["cost_usd"].as_f64().unwrap();
    let mut lost = None;
    for _ in 0..3 {
        // Enough for one request at its highest price, and not for two.
        let out = b.label(CLAUDE, &["--max-teacher-usd", "0.03"]);
        assert_eq!(b.lines("bin/asked.txt"), ["ticket one"], "{}", stderr(&out));
        assert!(b.lines("labeled.jsonl").is_empty());
        let lost = *lost.get_or_insert_with(cost);
        assert!(0.02 < lost && lost <= 0.03 && cost() == lost, "{lost}");
    }
    // More money buys the answer, and what was lost stays counted.
    b.script(json!({"ticket one": BILLING}));
    let out = b.label(CLAUDE, &["--max-teacher-usd", "0.06"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(b.labels().len(), 1);
    let answered = 0.0015; // 1000 and 100 tokens at $1 and $5
    assert!(
        (cost() - lost.unwrap() - answered).abs() < 1e-6,
        "{}",
        cost()
    );
    assert_eq!(b.summary()["items_sent"], 1);
}

#[test]
fn an_over_long_item_stops_neither_the_run_nor_its_rerun() {
    let Some(b) = Bench::new("over_long", &["ticket one", "a long log", "ticket two"]) else {
        return;
    };
    b.script(json!({
        "ticket one": BILLING,
        "a long log": {"status": 400, "message": "prompt is too long: 208310 tokens > 200000 maximum"},
        "ticket two": BILLING,
    }));
    for _ in 0..2 {
        let out = b.label(CLAUDE, &[]);
        assert!(out.status.success(), "{}", stderr(&out));
        let labelled: Vec<String> = b.labels().into_iter().map(|l| l.0).collect();
        assert_eq!(labelled, ["ticket one", "ticket two"]);
        let rejected = b.rows("labeled.rejected.jsonl");
        assert_eq!(rejected.len(), 1, "{rejected:?}");
        assert_eq!(rejected[0]["id"], "a long log");
        assert_eq!(rejected[0]["reasons"], json!(["terminal_error"]));
        // The provider answers another item, so the refusal is this item's own. The rerun asks
        // nothing again: its journal holds the error next to the answers.
        assert_eq!(
            b.lines("bin/asked.txt"),
            ["ticket one", "a long log", "another item", "ticket two"]
        );
    }
    let journal = b.rows("labeled.answers.jsonl");
    let status: Vec<&Value> = journal[1..].iter().map(|l| &l["status"]).collect();
    assert_eq!(
        status,
        [&Value::Null, &json!("terminal_error"), &Value::Null]
    );
}

#[test]
fn a_refused_key_stops_the_teacher_at_once_and_blames_no_item() {
    let Some(b) = Bench::new("refused_key", &["ticket one", "ticket two"]) else {
        return;
    };
    let refused = json!({"status": 401, "message": "invalid x-api-key"});
    b.script(json!({"ticket one": refused, "ticket two": refused}));
    let out = b.label(CLAUDE, &[]);
    let err = stderr(&out);
    assert!(!out.status.success());
    assert!(
        err.contains("invalid x-api-key") && !err.contains("Traceback"),
        "{err}"
    );
    assert_eq!(b.lines("bin/asked.txt"), ["ticket one"]);
    // Only the header: no item carries the error, so the rerun with a good key asks for both.
    assert_eq!(b.lines("labeled.answers.jsonl").len(), 1);
    b.script(json!({"ticket one": BILLING, "ticket two": BILLING}));
    let out = b.label(CLAUDE, &[]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(b.labels().len(), 2);
}

#[test]
fn a_reply_with_prose_gives_its_answer_and_never_a_thought() {
    let Some(b) = Bench::new("prose", &["ticket one", "ticket two"]) else {
        return;
    };
    let thought = r#"<think>Maybe {"labels": {"dept": "billing", "escalate": "false"}}"#;
    b.script(json!({
        "ticket one": format!(
            "{thought} fits.</think>\nBy {{the rules}}: {}\nI hope {{this}} helps.",
            r#"{"labels": {"dept": "technical", "escalate": "yes"}, "confidence": {"dept": 0.9}}"#
        ),
        // Cut off while it was still thinking: no answer.
        "ticket two": thought,
    }));
    let out = b.label(CLAUDE, &[]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(
        b.labels(),
        [("ticket one".into(), "technical".into(), true)]
    );
    let summary = b.summary();
    assert_eq!(summary["rejected_by_reason"], json!({"teacher_error": 1}));
    // The three tries at ticket two are paid for: 4 replies of 1000 and 100 tokens at $1 and $5.
    let cost = summary["cost_usd"].as_f64().unwrap();
    assert!((cost - 4.0 * 0.0015).abs() < 1e-9, "{summary}");
}

#[test]
fn a_v015_journal_of_a_provider_teacher_is_still_reused() {
    let Some(b) = Bench::new("v015_journal", &["ticket one", "ticket two"]) else {
        return;
    };
    let first = "mock:first";
    assert!(b.label(first, &[]).status.success());
    // The journal as v0.1.5 left it: the hash of that version's teacher.py in its header, and one
    // answer that only the journal can give.
    let journal = b.dir.join("labeled.answers.jsonl");
    let mut lines = b.lines("labeled.answers.jsonl");
    let v015 = json!({"teacher": "teacher:mock:first", "prompt_sha256": "0".repeat(64)});
    lines[0] = v015.to_string();
    lines[1] = lines[1].replace("billing", "technical");
    std::fs::write(&journal, lines[..2].join("\n") + "\n").unwrap();
    let out = b.label(first, &[]);
    assert!(out.status.success(), "{}", stderr(&out));
    let departments: Vec<String> = b.labels().into_iter().map(|l| l.1).collect();
    assert_eq!(departments, ["technical", "billing"]);

    // Another model's answers stay refused.
    let out = b.label("mock:last", &[]);
    assert!(!out.status.success());
    assert!(stderr(&out).contains("labeled.answers.jsonl"));
}

#[test]
fn a_budget_or_price_that_is_not_an_amount_is_refused() {
    let Some(b) = Bench::new("nan_budget", &["ticket one"]) else {
        return;
    };
    for flag in [
        "--max-teacher-usd=nan",
        "--max-teacher-usd=-1",
        "--price-in-per-mtok=nan",
        "--price-out-per-mtok=-5",
    ] {
        let out = b.label("mock:first,cost=1", &[flag]);
        assert!(!out.status.success(), "{flag} was taken");
        let name = flag.split('=').next().unwrap();
        assert!(stderr(&out).contains(name), "{}", stderr(&out));
        assert!(b.lines("labeled.answers.jsonl").is_empty());
    }
}

/// A `--teacher-cmd` teacher at $1 per item. Without `$1/up` it dies after a cost it cannot give to
/// an item, and without `$1/fixed` it cannot answer "a long log".
const COMMAND_PY: &str = r#"import json, os, sys

there = lambda name: os.path.exists(os.path.join(sys.argv[1], name))
if not there("up"):
    print(json.dumps({"id": None, "cost_usd": 1.0}))
    sys.exit(1)
for line in sys.stdin:
    item = json.loads(line)["id"]
    with open(os.path.join(sys.argv[1], "asked.txt"), "a") as log:
        log.write(item + "\n")
    out = {"id": item, "cost_usd": 1.0}
    if item == "a long log" and not there("fixed"):
        out["terminal_error"] = "context length exceeded"
    else:
        out["ground_truth"] = {"dept": "billing", "escalate": False}
    print(json.dumps(out), flush=True)
"#;

#[test]
fn retry_errors_asks_again_for_the_errors_alone_and_their_cost_still_counts() {
    let Some(b) = Bench::new("retry_errors", &["ticket one", "a long log", "ticket two"]) else {
        return;
    };
    let at = |name: &str| b.dir.join(name);
    std::fs::write(at("teacher.py"), COMMAND_PY).unwrap();
    let label =
        |retry_errors: bool, max_teacher_usd: Option<f64>| -> anyhow::Result<LabelSummary> {
            run(&LabelOptions {
                queue: at("queue.jsonl"),
                schema: at("schema.json"),
                teacher: Teacher::Cmd(format!(
                    "python3 '{}' '{}'",
                    at("teacher.py").display(),
                    b.dir.display()
                )),
                max_teacher_usd,
                min_teacher_confidence: 0.0,
                audit_val: None,
                audit_val_sample: 0,
                min_teacher_val_acc: None,
                round: 1,
                output: at("labeled.jsonl"),
                audit_cache_dir: at("audit"),
                retry_errors,
            })
        };
    // (accepted, terminal errors, dollars spent so far, items asked so far)
    let state = |s: LabelSummary| {
        let errors = s.rejected_by_reason.get("terminal_error").copied();
        assert_eq!(s.rejected, errors.unwrap_or(0), "{s:?}");
        let asked = b.lines("asked.txt").len();
        (s.accepted, errors, s.cost_usd, asked)
    };
    label(false, None).unwrap_err();
    std::fs::write(at("up"), "").unwrap();
    // What the failed run paid is counted, though no item got its answer.
    assert_eq!(state(label(false, None).unwrap()), (2, Some(1), 4.0, 3));
    std::fs::write(at("fixed"), "").unwrap();
    assert_eq!(state(label(false, None).unwrap()), (2, Some(1), 4.0, 3));
    // A budget that is spent already buys no second try, and the item keeps its error.
    let spent = label(true, Some(4.0)).unwrap();
    assert_eq!(state(spent), (2, Some(1), 4.0, 3));
    assert_eq!(state(label(true, None).unwrap()), (3, None, 5.0, 4));
    assert_eq!(b.lines("asked.txt")[3], "a long log");
    // Its answer has replaced the error, with the flag and without.
    for retry_errors in [false, true] {
        assert_eq!(state(label(retry_errors, None).unwrap()), (3, None, 5.0, 4));
    }
}
