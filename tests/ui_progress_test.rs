//! The event stream, the reader that follows it, and the dashboard, drawn into a terminal in
//! memory.

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use indicatif::{ProgressDrawTarget, TermLike};
use lemmata::ui::progress::{Cost, Dashboard, Event, EventKind, EventTail, JobState, ProgressMode};
use serde_json::Value;

/// What the plan says `train.py` writes.
const STEP: &str = r#"{"event":"step","run_id":"ft_1","step":45,"total_steps":60,"epoch":0.9,"train_loss":0.341,"lr":0.000142,"tok_per_sec":18420,"gpu_vram_gb":11.4,"gpu_vram_total_gb":24.0,"gpu_util_pct":94,"elapsed_s":38.2,"eta_s":42.9}"#;
const EVAL: &str = r#"{"event":"eval","run_id":"ft_1","step":40,"val_loss":0.351,"val_true_nll":0.319,"val_acc":0.884,"val_macro_f1":0.874,"val_ece":0.042,"is_best":true,"bad_evals":0,"patience":3}"#;
/// A name that tries to recolour the terminal, clear it, and start a line of its own.
const HOSTILE: &str = "ft\x1b[31m\x1b[2J\x1b]0;x\x07\r\n\u{9b}5mEND";

fn event(line: &str) -> Event {
    Event::parse(line).unwrap_or_else(|| panic!("no event in {line}"))
}

/// A `step` event of a run of 100 steps.
fn step(step: u64) -> Event {
    let loss = step as f64 / 1000.0;
    event(&format!(
        r#"{{"event":"step","step":{step},"total_steps":100,"train_loss":{loss}}}"#
    ))
}

fn secs(n: u64) -> Duration {
    Duration::from_secs(n)
}

// --- A terminal in memory ---------------------------------------------------

/// A terminal that wraps, scrolls, and shows wide characters like a real one. It takes no escape
/// codes: the bars move its cursor through [`TermLike`], and nothing else may.
#[derive(Debug, Clone)]
struct Terminal(Arc<Mutex<Screen>>);

#[derive(Debug)]
struct Screen {
    rows: usize,
    cols: usize,
    /// All lines, those that have scrolled off the top too.
    lines: Vec<Vec<char>>,
    /// The first line on the screen.
    top: usize,
    row: usize,
    col: usize,
}

impl Screen {
    fn put(&mut self, text: &str) {
        for c in text.chars() {
            let width = match c {
                '\n' => {
                    self.go_to(self.row + 1);
                    0
                }
                '\r' => {
                    self.col = 0;
                    0
                }
                '\u{300}'..='\u{36f}' => 0,
                '\u{1100}'..='\u{115f}' | '\u{2e80}'..='\u{d7a3}' | '\u{1f300}'..='\u{1faff}' => 2,
                c => {
                    assert!(!c.is_control(), "{c:?} reached the terminal in {text:?}");
                    1
                }
            };
            for i in 0..width {
                if self.col == self.cols {
                    self.go_to(self.row + 1);
                }
                let line = &mut self.lines[self.row];
                line.resize(line.len().max(self.col + 1), ' ');
                line[self.col] = if i == 0 { c } else { '\0' };
                self.col += 1;
            }
        }
    }

    fn go_to(&mut self, row: usize) {
        (self.row, self.col) = (row, 0);
        self.lines.resize(self.lines.len().max(row + 1), Vec::new());
        self.top = self.top.max((row + 1).saturating_sub(self.rows));
    }
}

impl Terminal {
    fn new(rows: u16, cols: u16) -> Self {
        Self(Arc::new(Mutex::new(Screen {
            rows: rows.into(),
            cols: cols.into(),
            lines: vec![Vec::new()],
            top: 0,
            row: 0,
            col: 0,
        })))
    }

    fn screen(&self) -> MutexGuard<'_, Screen> {
        self.0.lock().unwrap()
    }

    /// Every line that is not empty, without the padding at its end.
    fn lines(&self) -> Vec<String> {
        let screen = self.screen();
        let text = |line: &Vec<char>| line.iter().filter(|c| **c != '\0').collect::<String>();
        let lines = screen.lines.iter().map(|l| text(l).trim_end().to_string());
        lines.filter(|l| !l.is_empty()).collect()
    }

    fn dashboard(&self, title: &str) -> Dashboard {
        let (size, target) = (self.clone(), Box::new(self.clone()));
        Dashboard::with_terminal(
            title,
            ProgressDrawTarget::term_like(target),
            Box::new(move || (size.height(), size.width())),
            Box::new(self.clone()),
        )
    }
}

impl Write for Terminal {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.screen().put(std::str::from_utf8(bytes).unwrap());
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl TermLike for Terminal {
    fn width(&self) -> u16 {
        self.screen().cols as u16
    }
    fn height(&self) -> u16 {
        self.screen().rows as u16
    }
    fn move_cursor_up(&self, n: usize) -> io::Result<()> {
        let mut screen = self.screen();
        screen.row = screen.row.saturating_sub(n).max(screen.top);
        Ok(())
    }
    fn move_cursor_down(&self, n: usize) -> io::Result<()> {
        let mut screen = self.screen();
        screen.row = (screen.row + n).min(screen.top + screen.rows - 1);
        Ok(())
    }
    fn move_cursor_right(&self, _: usize) -> io::Result<()> {
        unreachable!("bars are redrawn line by line")
    }
    fn move_cursor_left(&self, _: usize) -> io::Result<()> {
        unreachable!("bars are redrawn line by line")
    }
    fn write_line(&self, text: &str) -> io::Result<()> {
        self.write_str(&format!("{text}\n"))
    }
    fn write_str(&self, text: &str) -> io::Result<()> {
        self.screen().put(text);
        Ok(())
    }
    fn clear_line(&self) -> io::Result<()> {
        let mut screen = self.screen();
        let row = screen.row;
        screen.lines[row].clear();
        screen.col = 0;
        Ok(())
    }
    fn flush(&self) -> io::Result<()> {
        Ok(())
    }
}

/// A log file in memory.
#[derive(Clone, Default)]
struct Log(Arc<Mutex<Vec<u8>>>);

impl Write for Log {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().write(bytes)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Log {
    /// The log's lines, each of which has to be a JSON object without control characters.
    fn lines(&self) -> Vec<Value> {
        json_lines(&self.0.lock().unwrap())
    }
}

fn json_lines(bytes: &[u8]) -> Vec<Value> {
    let text = std::str::from_utf8(bytes).unwrap();
    let hidden = text.chars().find(|c| c.is_control() && *c != '\n');
    assert_eq!(hidden, None, "in {text}");
    assert!(text.is_empty() || text.ends_with('\n'), "{text}");
    let lines = text.lines().map(serde_json::from_str);
    lines.collect::<Result<_, _>>().expect(text)
}

fn events_of<'a>(lines: &'a [Value], kind: &str) -> Vec<&'a Value> {
    lines.iter().filter(|l| l["event"] == kind).collect()
}

// --- The event stream -------------------------------------------------------

#[test]
fn an_event_takes_what_it_knows_and_forgives_the_rest() {
    let ev = event(STEP);
    assert_eq!(ev.kind, EventKind::Step);
    assert_eq!((ev.step, ev.total_steps), (Some(45), Some(60)));
    assert_eq!(
        (ev.tok_per_sec, ev.gpu_util_pct),
        (Some(18420.0), Some(94.0))
    );
    assert_eq!((ev.val_loss, ev.is_best, ev.error), (None, None, None));
    let ev = event(EVAL);
    assert_eq!((ev.val_macro_f1, ev.is_best), (Some(0.874), Some(true)));
    assert_eq!(
        event(r#"{"event":"oom_backoff"}"#).kind,
        EventKind::OomBackoff
    );

    // The bare words that Python writes, beside a string that holds the same words.
    let line = r#"{"event":"failed","train_loss":NaN,"val_loss":-Infinity,"lr":Infinity,"error":"\"loss\": NaN \\"}"#;
    let ev = event(line);
    assert!(ev.train_loss.unwrap().is_nan());
    assert_eq!(ev.val_loss, Some(f64::NEG_INFINITY));
    assert_eq!(ev.lr, Some(f64::INFINITY));
    assert_eq!(ev.error.as_deref(), Some("\"loss\": NaN \\"));

    // Null, other types, other fields, and the name that other trainers use for the loss.
    let line = r#"{"event":"step","step":-1,"total_steps":"many","train_loss":null,"loss":0.5,"is_best":1,"new":[{}]}"#;
    let ev = event(line);
    assert_eq!((ev.step, ev.total_steps, ev.is_best), (None, None, None));
    assert_eq!(ev.train_loss, Some(0.5));

    let error = serde_json::json!({"event": "failed", "error": HOSTILE}).to_string();
    assert!(!event(&error).error.unwrap().contains(char::is_control));

    for line in [
        "",
        "  ",
        "Epoch 1",
        "[1]",
        "{}",
        r#"{"event":"warp"}"#,
        &STEP[..60],
    ] {
        assert_eq!(Event::parse(line), None, "{line}");
    }
}

#[test]
fn the_reader_follows_a_file_that_comes_grows_and_is_replaced() {
    let name = format!("lemmata_ui_tail_{}.jsonl", std::process::id());
    let path: PathBuf = std::env::temp_dir().join(name);
    let _ = std::fs::remove_file(&path);
    let mut tail = EventTail::new(&path);
    let mut read = || -> Vec<u64> {
        let events = tail.read().unwrap();
        events.iter().map(|e| e.step.unwrap()).collect()
    };
    let line = |run: &str, step: u64| {
        format!("{{\"event\":\"step\",\"run_id\":\"{run}\",\"step\":{step},\"error\":\"é\"}}\n")
    };
    let none: [u64; 0] = [];
    assert_eq!(read(), none, "there is no file yet");

    // It grows, and one write stops in the middle of a character.
    let third = line("a", 3);
    let cut = third.find('é').unwrap() + 1;
    let half = [
        line("a", 1).as_bytes(),
        line("a", 2).as_bytes(),
        &third.as_bytes()[..cut],
    ]
    .concat();
    std::fs::write(&path, &half).unwrap();
    assert_eq!(read(), [1, 2]);
    assert_eq!(read(), none);
    let whole = [line("a", 1), line("a", 2), third, line("a", 4)].concat();
    std::fs::write(&path, &whole).unwrap();
    assert_eq!(read(), [3, 4]);

    // A newer copy of the same file, as it comes from S3, brings only what is new.
    let copy = path.with_extension("copy");
    std::fs::write(&copy, whole + &line("a", 5)).unwrap();
    std::fs::rename(&copy, &path).unwrap();
    assert_eq!(read(), [5]);

    // A trainer that goes on from a checkpoint may first cut what came after it.
    let cut: String = (1..=3).map(|n| line("a", n)).collect();
    std::fs::write(&path, &cut).unwrap();
    assert_eq!(read(), [1, 2, 3]);
    std::fs::write(&path, cut + &line("a", 4)).unwrap();
    assert_eq!(read(), [4]);

    // Another run's file is read from its start, whether it is longer or shorter.
    let longer: String = (1..=9).map(|n| line("b", n)).collect();
    std::fs::write(&path, longer).unwrap();
    assert_eq!(read(), [1, 2, 3, 4, 5, 6, 7, 8, 9]);
    std::fs::write(&path, line("c", 1)).unwrap();
    assert_eq!(read(), [1]);
    std::fs::write(&path, "").unwrap();
    assert_eq!(read(), none);
    std::fs::write(&path, line("c", 1)).unwrap();
    assert_eq!(read(), [1]);
    std::fs::remove_file(&path).unwrap();
    assert_eq!(read(), none);
}

// --- Bars -------------------------------------------------------------------

#[test]
fn a_job_shows_as_a_bar_and_leaves_one_line() {
    let term = Terminal::new(24, 140);
    let mut dash = term.dashboard("climb routing");
    let start = Instant::now();
    dash.add_job("ft_laya_r16", Some(0.832));
    dash.add_job("ft_pius_r8", None);
    dash.event("ft_laya_r16", &event(STEP));
    dash.event("ft_laya_r16", &event(EVAL));
    dash.cost(Cost {
        spent_usd: 1.42,
        hourly_usd: Some(2.14),
        budget_usd: Some(10.0),
    });
    dash.tick(start + secs(754));
    let bar = "[ft_laya_r16] ████████░░ 45/60 (75%) ETA 00:00 | loss 0.341 | val F1 0.874 | acc 88.4% | NLL 0.351 * | 18.4k tok/s | VRAM 11.4/24G (GPU 94%)";
    let header =
        "climb routing | 1 running on 1 GPU, 1 queued | 12:34 | $1.42 / $10.00 budget, $2.14/hr";
    assert_eq!(term.lines(), [header, bar]);

    // The ETA counts down from the newest event.
    dash.event("ft_laya_r16", &event(&STEP.replace("45,", "46,")));
    dash.tick(start + secs(757));
    assert!(
        term.lines()[1].contains(" 46/60 (76%) ETA 00:39 |"),
        "{:?}",
        term.lines()
    );

    // What other programs print goes above the bars, wrapped as the terminal does it.
    dash.log("Downloading 1%\rDownloading 100%\r\n");
    dash.log(&"字".repeat(100));
    let oom = r#"{"event":"oom_backoff","step":46,"batch_size":8,"grad_accum":4}"#;
    dash.event("ft_laya_r16", &event(oom));
    let lines = term.lines();
    assert_eq!(
        lines[..3],
        ["Downloading 100%", &"字".repeat(70), &"字".repeat(30)]
    );
    assert!(
        lines[3].ends_with("at step 46: goes on with batch size 8 and gradient accumulation 4")
    );
    assert!(lines[5].starts_with("[ft_laya_r16]"), "{lines:?}");
    assert_eq!(lines.len(), 6);

    // A terminal echoes Ctrl-C where its cursor is.
    term.screen().put("^C");
    dash.job_cost("ft_laya_r16", 0.17);
    dash.state("ft_laya_r16", JobState::Done, "");
    dash.event("ft_laya_r16", &event(&STEP.replace("45,", "59,")));
    dash.state("ft_laya_r16", JobState::Failed, "");
    dash.state("ft_pius_r8", JobState::Interrupted, "Spot reclaim");
    drop(dash);
    assert_eq!(
        term.lines()[4..],
        [
            "✓ [ft_laya_r16] done at 46/60 | val F1 0.874 (+4.2 pts) | 00:38 | $0.17",
            "✗ [ft_laya_r16] failed at 46/60 | val F1 0.874 (+4.2 pts) | 00:38 | $0.17",
            "- [ft_pius_r8] interrupted | Spot reclaim",
            "climb routing | 1 interrupted, 1 failed | 12:37 | $1.42 / $10.00 budget, $2.14/hr",
        ]
    );
    // The shell's prompt gets a line of its own.
    let screen = term.screen();
    assert_eq!((screen.row, screen.col), (term_rows(&screen), 0));
}

/// The row under the last line with text.
fn term_rows(screen: &Screen) -> usize {
    let text = |line: &Vec<char>| line.iter().any(|c| *c != ' ');
    screen.lines.iter().rposition(text).map_or(0, |i| i + 1)
}

#[test]
fn a_run_is_compared_with_the_model_before_training() {
    let eval = |step: u64, f1: f64, best: bool| {
        event(&format!(
            r#"{{"event":"eval","step":{step},"val_macro_f1":{f1},"is_best":{best}}}"#
        ))
    };
    for (baseline, best, expected) in [
        (None, true, " (+4.0 pts)"),
        (Some(0.5), true, " (+36.0 pts)"),
        // Untrained heads are nothing to compare with.
        (None, false, ""),
    ] {
        let term = Terminal::new(24, 140);
        let mut dash = term.dashboard("finetune run");
        dash.add_job("a", baseline);
        dash.event("a", &eval(0, 0.82, best));
        dash.event("a", &eval(10, 0.86, true));
        dash.state("a", JobState::Done, "");
        drop(dash);
        let line = format!("✓ [a] done at step 10 | val F1 0.860{expected} | 00:00");
        assert_eq!(term.lines(), [line]);
    }
}

#[test]
fn a_bar_never_moves_backwards() {
    let term = Terminal::new(24, 100);
    let mut dash = term.dashboard("t");
    let at = |dash: &mut Dashboard| {
        dash.tick(Instant::now());
        let line = term.lines()[1].clone();
        line.split_whitespace().nth(2).unwrap().to_string()
    };
    for n in [10, 20, 10, 20, 15] {
        dash.event("a", &step(n));
    }
    assert_eq!(at(&mut dash), "20/100");
    assert!(term.lines()[1].contains("loss 0.020"), "of step 20");
    // A late validation of step 15 is news, but it does not move the bar.
    dash.event("a", &event(r#"{"event":"eval","step":15,"val_acc":0.5}"#));
    assert_eq!(at(&mut dash), "20/100");
    assert!(term.lines()[1].contains("val acc 0.500"));

    // A resumed job goes on from its checkpoint, and catches up before the bar moves again.
    dash.state("a", JobState::Interrupted, "");
    dash.state("a", JobState::Resumed, "");
    dash.event("a", &step(16));
    assert_eq!(at(&mut dash), "20/100");
    dash.event("a", &step(21));
    assert_eq!(at(&mut dash), "21/100");

    // Another run, or a job that has to start again, starts at its own step.
    dash.event(
        "a",
        &event(r#"{"event":"step","run_id":"x","step":30,"total_steps":100}"#),
    );
    dash.event(
        "a",
        &event(r#"{"event":"step","run_id":"y","step":2,"total_steps":100}"#),
    );
    assert_eq!(at(&mut dash), "2/100");
    dash.state("a", JobState::Failed, "");
    dash.state("a", JobState::Starting, "");
    dash.event("a", &step(1));
    dash.tick(Instant::now());
    assert!(
        term.lines().last().unwrap().contains(" 1/100 (1%)"),
        "{:?}",
        term.lines()
    );
}

#[test]
fn bars_fit_every_terminal() {
    let names = [
        "a",
        "ft_gte_modernbert_base_sharp_temperature_r32_a",
        "ft_gte_modernbert_base_sharp_temperature_r32_b",
        "字字字字字字字字字字字字字字字字",
        "e\u{301}\u{301}\u{202e}🙂",
        HOSTILE,
    ];
    for (rows, cols) in [
        (1, 10),
        (2, 20),
        (3, 24),
        (5, 40),
        (24, 80),
        (24, 120),
        (50, 300),
    ] {
        let term = Terminal::new(rows, cols);
        let mut dash = term.dashboard("climb a_rather_long_schema_name_with_many_questions");
        let start = Instant::now();
        for i in 0..5 {
            for (n, name) in names.iter().enumerate() {
                let id = format!("{name}{n}");
                dash.event(&id, &event(&STEP.replace("45,", &format!("{},", 45 + i))));
                dash.event(&id, &event(&EVAL.replace("40,", &format!("{},", 40 + i))));
            }
            dash.state("1", JobState::Interrupted, HOSTILE);
            dash.tick(start + secs(i));
            let lines = term.lines();
            // The header, a line per job or a count of those left out, and nothing left behind
            // by the bars before.
            assert!(lines[0].starts_with("climb "), "{lines:?}");
            assert_eq!(term.screen().top, 0, "{lines:?}");
            let jobs = names.len() + 1;
            assert_eq!(
                lines.len(),
                (jobs + 1).min((rows as usize - 1).max(2)).min(rows.into())
            );
            assert_eq!(
                lines.last().unwrap().contains("more"),
                usize::from(rows) < jobs + 2 && rows > 1
            );
            let wide = lines.iter().map(|l| l.chars().count()).max();
            assert!(wide <= Some(cols.into()), "{lines:?}");
            if (rows, cols) == (24, 80) {
                // Two names that differ at their end still do, and the numbers line up.
                assert!(
                    lines[2].starts_with("[ft_gte_modern…ature_r32_a1] "),
                    "{lines:?}"
                );
                assert!(
                    lines[3].starts_with("[ft_gte_modern…ature_r32_b2] "),
                    "{lines:?}"
                );
                let at = |line: &String| line.split("/60").next().unwrap().chars().count();
                assert!(lines[1..7].iter().all(|l| at(l) == 31), "{lines:?}");
            }
        }
        drop(dash);
        assert_eq!(term.screen().col, 0);
        let text = term.lines().concat().replace(' ', "");
        assert!(text.contains("|6runningon6GPUs,1interrupted|"), "{text}");
    }
}

// --- JSON lines -------------------------------------------------------------

#[test]
fn a_log_gets_few_lines_and_no_escape_codes() {
    let log = Log::default();
    let mut dash = Dashboard::with_lines("finetune", Box::new(log.clone()));
    let start = Instant::now();
    dash.add_job("a", Some(0.5));
    // A minute of training with ten steps and a rewritten cost every second.
    for i in 0..600 {
        dash.event("a", &step(i));
        dash.event("a", &step(i));
        if i % 100 == 50 {
            dash.event("a", &event(&EVAL.replace("40,", &format!("{i},"))));
        }
        dash.cost(Cost {
            spent_usd: i as f64,
            ..Cost::default()
        });
        dash.tick(start + secs(i) / 10);
    }
    let lines = log.lines();
    let steps = events_of(&lines, "step");
    assert_eq!(steps.len(), 12, "one in 5 seconds");
    // The line of step 50 gave way to the validation after it.
    let second = (&steps[1]["job"], &steps[1]["step"], &steps[1]["train_loss"]);
    assert_eq!(second, (&"a".into(), &51.into(), &0.051.into()));
    assert_eq!(events_of(&lines, "eval").len(), 6, "every one");
    assert_eq!(events_of(&lines, "cost").len(), 2);
    let order: Vec<u64> = lines.iter().filter_map(|l| l["step"].as_u64()).collect();
    assert!(order.is_sorted(), "{order:?}");
    let states: Vec<&Value> = events_of(&lines, "state")
        .iter()
        .map(|l| &l["state"])
        .collect();
    assert_eq!(states, ["queued", "running"]);

    // The last step before a pause comes out when its turn comes, without another event.
    dash.event("a", &step(600));
    dash.tick(start + secs(61));
    dash.tick(start + secs(70));
    assert_eq!(log.lines().last().unwrap()["step"], 600);

    for kind in ["checkpoint", "oom_backoff", "failed"] {
        let line = format!(r#"{{"event":"{kind}","step":600,"error":"no space left"}}"#);
        dash.event("a", &event(&line));
        dash.event("a", &event(&line));
        assert_eq!(events_of(&log.lines(), kind).len(), 1, "once");
    }
    dash.log(HOSTILE);
    dash.log("\r\n");
    dash.state("a", JobState::Failed, "");
    dash.state("a", JobState::Failed, "");
    dash.state(HOSTILE, JobState::Pruned, HOSTILE);
    let lines = log.lines();
    assert_eq!(events_of(&lines, "log").len(), 1);
    let failed = lines
        .iter()
        .filter(|l| l["state"] == "failed")
        .collect::<Vec<_>>();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0]["note"], "no space left");
    assert_eq!(failed[0]["step"], 600);
    assert_eq!(failed[0]["delta_f1_pts"], 37.4);
    drop(dash);
    let summary = log.lines().pop().unwrap();
    assert_eq!(summary["event"], "summary");
    assert_eq!(
        summary["jobs"],
        serde_json::json!({"failed": 1, "pruned": 1})
    );
}

/// Runs as a child of the test below, in a mode that its environment names.
#[test]
fn child_with_a_dashboard() {
    let mode = match std::env::var("LEMMATA_TEST_PROGRESS").as_deref() {
        Ok("auto") => ProgressMode::Auto,
        Ok("plain") => ProgressMode::Plain,
        Ok("jsonl") => ProgressMode::Jsonl,
        Ok("none") => ProgressMode::None,
        _ => return,
    };
    let mut dash = Dashboard::new(mode, "child");
    dash.event("a", &step(1));
    dash.tick(Instant::now());
    dash.state("a", JobState::Done, "");
}

#[test]
fn a_pipe_gets_plain_by_default_and_json_lines_when_requested_and_nothing_on_stdout() {
    for mode in ["auto", "plain"] {
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_with_a_dashboard", "--nocapture"])
            .env("LEMMATA_TEST_PROGRESS", mode)
            .output()
            .unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert!(out.status.success(), "{stdout}");
        assert!(!stdout.contains("step 1/100"), "{stdout}");
        assert!(stderr.contains("step 1/100"), "{mode}: {stderr}");
        assert!(stderr.contains("✓ [a] done"), "{mode}: {stderr}");
        assert!(
            !stderr.contains('\x1b') && !stderr.contains('\r'),
            "{stderr:?}"
        );
    }
    for (mode, expected) in [("jsonl", 5), ("none", 0)] {
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "child_with_a_dashboard", "--nocapture"])
            .env("LEMMATA_TEST_PROGRESS", mode)
            .output()
            .unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert!(out.status.success(), "{stdout}");
        assert!(!stdout.contains("child\""), "{stdout}");
        assert!(!stdout.contains('{'), "{stdout}");
        assert_eq!(json_lines(&out.stderr).len(), expected, "{mode}");
    }
}

#[test]
fn eval_progress_displays_val_nll_with_best_star_in_plain_and_tui() {
    // Even when F1 dips slightly, a lower val NLL triggers is_best=true (`*`), so showing
    // `NLL 0.341 *` alongside F1 and acc makes best-checkpoint selection transparent.
    let ev = event(
        r#"{"event":"eval","run_id":"ft_1","step":20,"total_steps":60,"val_loss":0.341,"val_true_nll":0.341,"val_acc":0.878,"val_macro_f1":0.875,"is_best":true}"#,
    );

    // Plain mode
    let buf = Log::default();
    let mut plain = Dashboard::with_plain("finetune", Box::new(buf.clone()));
    plain.add_job("ft_1", None);
    plain.event("ft_1", &ev);
    drop(plain);
    let plain_out = String::from_utf8(buf.0.lock().unwrap().clone()).unwrap();
    assert!(
        plain_out.contains("val F1 0.875 | acc 87.8% | NLL 0.341 *"),
        "expected val F1 | acc | NLL * in plain eval line:\n{plain_out}"
    );
    for line in plain_out.lines() {
        assert!(
            line.chars().count() <= 80,
            "plain line exceeded 80 cols: {line:?}"
        );
    }

    // TUI mode
    let term = Terminal::new(24, 140);
    let mut tui = term.dashboard("finetune");
    tui.add_job("ft_1", None);
    tui.event("ft_1", &step(20));
    tui.event("ft_1", &ev);
    tui.tick(Instant::now());
    let tui_out = term.lines().join("\n");
    assert!(
        tui_out.contains("val F1 0.875 | acc 87.8% | NLL 0.341 *"),
        "expected val F1 | acc | NLL * in TUI bar:\n{tui_out}"
    );
}
