//! [`run_jobs`](super::run_jobs) for a person: a live dashboard, and Ctrl-C.

use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::{JobOutcome, JobState, JobTelemetryUpdate, RunRequest, Stop};
use crate::ui::progress::{Cost, Dashboard, Event, JobState as Shown};

/// The reason of a [`JobTelemetryUpdate`] or a [`JobOutcome`] in words.
pub fn explain(reason: &str) -> &str {
    match reason {
        "spot" => "Spot took the instance back",
        "time_limit" => "it reached its time limit",
        "train_error" => "train.py failed",
        "worker_error" => "the instance could not run the training",
        "artifact_upload" => "its artifacts could not be stored",
        other => other,
    }
}

/// Shows remote jobs on a [`Dashboard`], and stops them on Ctrl-C. Give [`Watch::update`] to
/// `run_jobs`, and what `run_jobs` returns to [`Watch::finish`].
pub struct Watch {
    dash: Dashboard,
    /// Cost so far and price per hour of each job.
    costs: HashMap<String, (f64, f64)>,
    /// What the same budget paid before these jobs.
    spent_before: f64,
    budget_usd: Option<f64>,
    /// Jobs that were interrupted, and whose next instance does not train yet.
    interrupted: HashSet<String>,
    /// Jobs that the caller gave up.
    pruned: HashSet<String>,
    stopping: bool,
}

impl Watch {
    pub fn new(
        mut dash: Dashboard,
        requests: &[RunRequest],
        budget_usd: Option<f64>,
        spent_before: f64,
    ) -> Self {
        for r in requests {
            dash.add_job(&r.spec.name, None);
        }
        ctrl_c::catch();
        Self {
            dash,
            costs: HashMap::new(),
            spent_before,
            budget_usd,
            interrupted: HashSet::new(),
            pruned: HashSet::new(),
            stopping: false,
        }
    }

    pub fn update(&mut self, update: Option<&JobTelemetryUpdate>) -> ControlFlow<Stop> {
        if let Some(u) = update {
            let resumed = u.reason.as_deref() == Some("resumed");
            if u.state == JobState::Running && self.interrupted.remove(&u.name) && !resumed {
                // This takes the progress back to step 0, before the first event of the new launch.
                let note = "from the start, because no checkpoint was stored";
                self.dash.state(&u.name, Shown::Starting, note);
            }
            for event in u.events.iter().filter_map(|line| Event::parse(line)) {
                self.dash.event(&u.name, &event);
            }
            let hourly = if u.state.is_final() {
                0.0
            } else {
                u.hourly_usd
            };
            self.cost(&u.name, u.cost_usd, hourly);
            let why = u.reason.as_deref().map(explain).unwrap_or_default();
            let (state, note) = match u.state {
                JobState::Starting if self.interrupted.contains(&u.name) => (
                    Shown::Interrupted,
                    "a new instance boots and installs PyTorch",
                ),
                JobState::Starting => (Shown::Starting, "the instance boots and installs PyTorch"),
                JobState::Running if resumed => (Shown::Resumed, ""),
                JobState::Running => (Shown::Running, ""),
                JobState::Completed => (Shown::Done, ""),
                JobState::Interrupted => {
                    self.interrupted.insert(u.name.clone());
                    (Shown::Interrupted, why)
                }
                JobState::Failed | JobState::Lost | JobState::Refused => (Shown::Failed, why),
            };
            self.dash.state(&u.name, state, note);
        }
        self.dash.tick(Instant::now());
        if !ctrl_c::PRESSED.load(Ordering::Relaxed) {
            return ControlFlow::Continue(());
        }
        if !self.stopping {
            self.stopping = true;
            self.dash.log(
                "Stopping the instances. Ctrl-C again leaves them alone: they stop at their time limit, and the same command finds them again.",
            );
        }
        ControlFlow::Break(Stop::All)
    }

    /// Shows that the caller gives up the job `name`, and why. It then returns [`Stop::Job`].
    pub fn pruned(&mut self, name: &str, why: &str) {
        self.pruned.insert(name.to_string());
        self.dash.state(name, Shown::Pruned, why);
    }

    fn cost(&mut self, name: &str, usd: f64, hourly_usd: f64) {
        self.costs.insert(name.to_string(), (usd, hourly_usd));
        self.dash.job_cost(name, usd);
        let sum = |part: fn(&(f64, f64)) -> f64| self.costs.values().map(part).sum::<f64>();
        self.dash.cost(Cost {
            spent_usd: self.spent_before + sum(|c| c.0),
            hourly_usd: Some(sum(|c| c.1)),
            budget_usd: self.budget_usd,
        });
    }

    /// Shows how the jobs ended, also those that never started, and gives the terminal back.
    pub fn finish(mut self, outcomes: &[JobOutcome]) {
        for end in outcomes {
            self.cost(&end.name, end.cost_usd, 0.0);
            if self.pruned.contains(&end.name) {
                continue;
            }
            let why = end.error.as_deref().map(explain).unwrap_or_default();
            let state = match end.state {
                JobState::Completed => Shown::Done,
                JobState::Interrupted => Shown::Interrupted,
                _ => Shown::Failed,
            };
            self.dash.state(&end.name, state, why);
        }
        self.dash.tick(Instant::now());
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        ctrl_c::release();
    }
}

/// The first Ctrl-C (or SIGTERM) asks the jobs to stop. The second one ends this process as usual.
#[cfg(unix)]
mod ctrl_c {
    use super::{AtomicBool, Ordering};

    pub static PRESSED: AtomicBool = AtomicBool::new(false);

    extern "C" fn on_signal(sig: libc::c_int) {
        PRESSED.store(true, Ordering::Relaxed);
        // SAFETY: signal is async-signal-safe.
        unsafe { libc::signal(sig, libc::SIG_DFL) };
    }

    pub fn catch() {
        PRESSED.store(false, Ordering::Relaxed);
        set(on_signal as extern "C" fn(libc::c_int) as libc::sighandler_t);
    }

    pub fn release() {
        set(libc::SIG_DFL);
    }

    fn set(handler: libc::sighandler_t) {
        // SAFETY: the handler only stores a flag and calls an async-signal-safe function.
        unsafe {
            libc::signal(libc::SIGINT, handler);
            libc::signal(libc::SIGTERM, handler);
        }
    }
}

#[cfg(not(unix))]
mod ctrl_c {
    pub static PRESSED: super::AtomicBool = super::AtomicBool::new(false);
    pub fn catch() {}
    pub fn release() {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct Lines(Arc<Mutex<Vec<u8>>>);

    impl Write for Lines {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn a_spot_stop_is_shown_as_one_run_that_goes_on_or_starts_over() {
        let out = Lines::default();
        let dash = Dashboard::with_lines("test", Box::new(out.clone()));
        let mut watch = Watch::new(dash, &[], Some(5.0), 1.0);
        let mut update = |name: &str, state, reason: Option<&str>, cost_usd, events: &[&str]| {
            let u = JobTelemetryUpdate {
                name: name.into(),
                job_id: format!("{name}-1"),
                state,
                reason: reason.map(String::from),
                exit_code: None,
                events: events.iter().map(|e| e.to_string()).collect(),
                heartbeat_age_secs: None,
                uptime_secs: 60,
                hourly_usd: 0.8,
                cost_usd,
            };
            assert!(watch.update(Some(&u)).is_continue());
        };
        let best = r#"{"event": "eval", "step": 40, "val_acc": 0.9, "is_best": true}"#;
        let worse = r#"{"event": "eval", "step": 60, "val_acc": 0.5, "is_best": false}"#;
        for (name, again) in [("job", Some("resumed")), ("lost", None)] {
            update(name, JobState::Starting, None, 0.0, &[]);
            update(name, JobState::Running, None, 0.1, &[best, "not an event"]);
            update(name, JobState::Interrupted, Some("spot"), 0.2, &[]);
            update(name, JobState::Starting, None, 0.2, &[]);
            update(name, JobState::Running, again, 0.3, &[worse]);
            update(name, JobState::Completed, None, 0.4, &[]);
        }
        let end = |name: &str, state, error: Option<&str>| JobOutcome {
            name: name.into(),
            state,
            job_ids: vec![],
            cost_usd: 0.4,
            uptime_secs: 60,
            error: error.map(String::from),
        };
        watch.pruned("slow", "behind the best trial");
        watch.finish(&[
            end("job", JobState::Completed, None),
            end("lost", JobState::Completed, None),
            end("slow", JobState::Interrupted, Some("It was stopped.")),
            end("late", JobState::Refused, Some("over the budget")),
        ]);

        let text = String::from_utf8(out.0.lock().unwrap().clone()).unwrap();
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let states: Vec<String> = lines
            .iter()
            .filter(|l| l["event"] == "state")
            .map(|l| {
                format!(
                    "{} {}",
                    l["job"].as_str().unwrap(),
                    l["state"].as_str().unwrap()
                )
            })
            .collect();
        assert_eq!(
            states,
            [
                "job queued",
                "job starting",
                "job running",
                "job interrupted",
                "job interrupted",
                "job resumed",
                "job done",
                "lost queued",
                "lost starting",
                "lost running",
                "lost interrupted",
                "lost interrupted",
                "lost starting",
                "lost running",
                "lost done",
                "slow queued",
                "slow pruned",
                "late queued",
                "late failed",
            ],
            "{text}"
        );
        // The best result survives an interruption, but not one that left no checkpoint.
        let done: Vec<_> = lines.iter().filter(|l| l["state"] == "done").collect();
        assert_eq!(
            (&done[0]["val_acc"], done[1].get("val_acc")),
            (&0.9.into(), None)
        );
        // The cost is the budget's.
        assert_eq!(done[0]["cost_usd"], 0.4);
        let cost = &lines.iter().find(|l| l["event"] == "cost").unwrap()["cost"];
        assert_eq!(cost["spent_usd"], 1.0);
        assert_eq!(cost["budget_usd"], 5.0);
    }
}
