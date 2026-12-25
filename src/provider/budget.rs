//! The budget reservation ledger: what launches have cost, and what running ones may still cost.
//!
//! One JSON file under an OS file lock. A launch first reserves its worst case (its time limit at
//! its highest price), so parallel launches, also from separate processes, never pass a budget
//! together. The ledger fails closed: a file that cannot be read stops every launch, and a
//! reservation keeps its full amount until something proves what the launch really cost.
//!
//! A crash can leave a reservation in one of these states:
//! - `reserved`: AWS was not called yet, so it is safe to release, but only once the owner cannot
//!   go on. [`BudgetLedger::begin_launch`] refuses a reservation that was released meanwhile.
//! - `launching`: an instance may run. The provider looks for it by the reservation id, which is a
//!   tag on the instance. If it finds none, the full amount counts as spent after the time limit.
//! - `launched`: the instance is known, and its billed time replaces the reservation at its end.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};

use super::now_secs;

/// EC2 bills from the launch, and the time limit counts from the first command after the boot, which
/// comes 60 to 90 seconds later.
pub(super) const BOOT_SECS: u64 = 120;

/// Extra hourly cost of a 120 GB gp3 root volume ($0.08/GB-month ≈ $0.0132/h) and one public
/// IPv4 address ($0.005/h) — about 2% on top of a `g6.xlarge` ($0.8048/h).
pub const EBS_ROOT_GB: f64 = 120.0;
pub const EBS_GP3_USD_PER_GB_MONTH: f64 = 0.08;
pub const PUBLIC_IPV4_HOURLY_USD: f64 = 0.005;
pub const INFRA_OVERHEAD_HOURLY_USD: f64 =
    PUBLIC_IPV4_HOURLY_USD + EBS_ROOT_GB * EBS_GP3_USD_PER_GB_MONTH / 730.0;

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

/// The most that one launch can cost: its boot and its whole time limit, including EBS root disk
/// and public IPv4 address overhead.
pub fn worst_case_usd(hourly_usd: f64, max_secs: u64) -> f64 {
    (hourly_usd + INFRA_OVERHEAD_HOURLY_USD) * (BOOT_SECS + max_secs) as f64 / 3600.0
}

/// Where the ledger lives, next to `runs/ledger.jsonl`.
pub const BUDGET_LEDGER_FILE: &str = "runs/.budget_reservations.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReservationState {
    Reserved,
    Launching,
    Launched,
    /// Closed: `spent_usd` is the cost.
    Settled,
}

/// One launch of one instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reservation {
    pub id: String,
    /// Launches that share a budget.
    pub scope: String,
    pub region: String,
    pub job_ids: Vec<String>,
    /// The name of each of `job_ids`: a job gets a new id at every launch.
    #[serde(default)]
    pub names: Vec<String>,
    pub instance_type: String,
    pub reserved_usd: f64,
    /// The price that turns billed time into dollars. Before the launch, the highest possible.
    pub hourly_usd: f64,
    /// Hourly overhead for attached EBS root volume and public IPv4 address.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub infra_hourly_usd: f64,
    /// The instance's time limit.
    pub max_secs: u64,
    pub created_at: u64,
    pub state: ReservationState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instance_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub launched_at: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spent_usd: Option<f64>,
}

impl Reservation {
    pub fn is_open(&self) -> bool {
        self.state != ReservationState::Settled
    }

    /// Whether its instance may still run: nothing closed it, and its time limit is not over.
    pub fn may_run(&self) -> bool {
        let from = self.launched_at.unwrap_or(self.created_at);
        self.is_open() && now_secs() < from + BOOT_SECS + self.max_secs
    }

    /// What this launch holds of its budget: the cost once it is known, else the reservation.
    fn committed_usd(&self) -> f64 {
        self.spent_usd.unwrap_or(self.reserved_usd)
    }
}

#[derive(Serialize, Deserialize)]
struct LedgerFile {
    version: u32,
    reservations: Vec<Reservation>,
}

/// The budget does not cover a launch. [`super::run_jobs`] tells this from a launch that failed.
#[derive(Debug)]
pub struct OverBudget(String);

impl std::fmt::Display for OverBudget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for OverBudget {}

/// Handle on the ledger file. Clones and separate processes share it safely.
#[derive(Debug, Clone)]
pub struct BudgetLedger {
    path: PathBuf,
}

impl BudgetLedger {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Every reservation, oldest first.
    pub fn reservations(&self) -> Result<Vec<Reservation>> {
        self.locked(|all| Ok(all.clone()))
    }

    /// Dollars that `scope` has spent or may still spend.
    pub fn committed_usd(&self, scope: &str) -> Result<f64> {
        self.locked(|all| Ok(committed(all, scope)))
    }

    /// Holds `r.reserved_usd`, or refuses when it takes the scope past `limit_usd`.
    pub fn reserve(&self, r: Reservation, limit_usd: Option<f64>) -> Result<()> {
        self.reserve_jobs(r, limit_usd, None)
    }

    /// The same. With `ended`, it also refuses a job when another open launch has one of that name
    /// that is not in `ended`, because that one may still run. This is one step with the reservation,
    /// so two processes cannot both start a run.
    pub(super) fn reserve_jobs(
        &self,
        r: Reservation,
        limit_usd: Option<f64>,
        ended: Option<&[String]>,
    ) -> Result<()> {
        if !r.reserved_usd.is_finite() || r.reserved_usd <= 0.0 {
            bail!("The cost of this launch is not known, so it cannot be reserved.");
        }
        if limit_usd.is_some_and(|l| !l.is_finite() || l < 0.0) {
            bail!("The budget must be a number of dollars, 0 or more.");
        }
        self.locked(|all| {
            if all.iter().any(|o| o.id == r.id) {
                bail!("Launch {} is already in the budget ledger.", r.id);
            }
            for open in all.iter().filter(|o| ended.is_some() && o.is_open()) {
                let mut jobs = open.names.iter().zip(&open.job_ids);
                let ended = ended.unwrap_or_default();
                if let Some((name, job_id)) =
                    jobs.find(|(name, id)| r.names.contains(name) && !ended.contains(id))
                {
                    bail!(
                        "{name} is not launched, because its earlier job {job_id} may still run in {}. `lemmata provider aws ls` shows what runs in the account. To start over, stop that job with `lemmata provider aws kill {job_id}`.",
                        open.region
                    );
                }
            }
            let held = committed(all, &r.scope);
            if let Some(limit) = limit_usd
                && held + r.reserved_usd > limit + 1e-9
            {
                let infra = if r.infra_hourly_usd > 0.0 {
                    format!(" + ${:.4}/h disk/IPv4", r.infra_hourly_usd)
                } else {
                    String::new()
                };
                bail!(OverBudget(format!(
                    "Not launched: ${held:.2} is spent or reserved, and this {} may cost ${:.2} (its boot and {:.2} h at ${:.4}/h{infra}), which passes the budget of ${limit:.2}. Raise the budget or lower the time limit.",
                    r.instance_type,
                    r.reserved_usd,
                    r.max_secs as f64 / 3600.0,
                    r.hourly_usd
                )));
            }
            all.push(r);
            Ok(())
        })
    }

    /// Records that AWS is about to be asked. After this, only an answer frees the reservation.
    pub fn begin_launch(&self, id: &str) -> Result<()> {
        self.update(id, |r| {
            if r.state != ReservationState::Reserved {
                bail!("Launch {id} is no longer reserved. Start it again.");
            }
            r.state = ReservationState::Launching;
            Ok(())
        })
    }

    /// Records the instance and the price that it runs at.
    pub fn launched(&self, id: &str, instance_id: &str, at: u64, hourly_usd: f64) -> Result<()> {
        self.update(id, |r| {
            if !r.is_open() {
                bail!("Launch {id} is already closed.");
            }
            r.state = ReservationState::Launched;
            r.instance_id = Some(instance_id.to_string());
            r.launched_at = Some(at);
            // An unknown price keeps the highest one.
            if hourly_usd.is_finite() && hourly_usd > 0.0 {
                r.hourly_usd = hourly_usd;
            }
            Ok(())
        })
    }

    /// Drops a reservation whose launch certainly did not happen. A settled cost stays.
    pub fn release(&self, id: &str) -> Result<()> {
        self.update(id, |r| match r.state {
            ReservationState::Launched => {
                bail!("Launch {id} runs an instance. Its cost must be settled.")
            }
            ReservationState::Settled => Ok(()),
            ReservationState::Reserved | ReservationState::Launching => {
                r.state = ReservationState::Settled;
                r.spent_usd = Some(0.0);
                Ok(())
            }
        })
    }

    /// Replaces the reservation by the cost of `billed_secs` (at least a minute), or by its full
    /// amount when the billed time is not known. Returns the cost. The first settlement counts.
    pub fn settle(&self, id: &str, billed_secs: Option<u64>) -> Result<f64> {
        let mut cost = 0.0;
        self.update(id, |r| {
            if r.is_open() {
                let spent = match billed_secs {
                    Some(secs) => {
                        (r.hourly_usd + r.infra_hourly_usd) * secs.max(60) as f64 / 3600.0
                    }
                    None => r.reserved_usd,
                };
                r.state = ReservationState::Settled;
                r.spent_usd = Some(spent);
            }
            cost = r.committed_usd();
            Ok(())
        })?;
        Ok(cost)
    }

    fn update(&self, id: &str, change: impl FnOnce(&mut Reservation) -> Result<()>) -> Result<()> {
        self.locked(|all| match all.iter_mut().find(|r| r.id == id) {
            Some(r) => change(r),
            None => bail!("Launch {id} is not in {}.", self.path.display()),
        })
    }

    /// Runs `f` on the ledger while no other thread or process can, and saves what `f` changed.
    fn locked<T>(&self, f: impl FnOnce(&mut Vec<Reservation>) -> Result<T>) -> Result<T> {
        let dir = match self.path.parent() {
            Some(d) if !d.as_os_str().is_empty() => d,
            _ => Path::new("."),
        };
        std::fs::create_dir_all(dir).with_context(|| format!("Cannot create {}", dir.display()))?;
        // The lock is a file of its own, because a save replaces the ledger file.
        let lock_path = self.path.with_extension("lock");
        let mut lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .with_context(|| format!("Cannot open {}", lock_path.display()))?;
        lock.lock()
            .with_context(|| format!("Cannot lock {}", lock_path.display()))?;

        let mut all = self.read(&lock).with_context(|| {
            format!(
                "The budget ledger {} cannot be used, so nothing is launched. Restore the file. If you want to start from zero, first check that no instance runs, then delete it and {}.",
                self.path.display(),
                lock_path.display()
            )
        })?;
        let before = all.clone();
        let out = f(&mut all)?;
        if all != before {
            let tmp = self.path.with_extension("tmp");
            let mut file =
                File::create(&tmp).with_context(|| format!("Cannot write {}", tmp.display()))?;
            serde_json::to_writer_pretty(
                &mut file,
                &LedgerFile {
                    version: 1,
                    reservations: all,
                },
            )?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            std::fs::rename(&tmp, &self.path)
                .with_context(|| format!("Cannot replace {}", self.path.display()))?;
            // From now on, a missing ledger file is an error, not an empty ledger.
            if lock.metadata()?.len() == 0 {
                lock.write_all(b"The lock of the budget ledger.\n")?;
                lock.sync_all()?;
            }
        }
        Ok(out)
        // Closing the file releases the lock.
    }

    fn read(&self, lock: &File) -> Result<Vec<Reservation>> {
        let text = match std::fs::read_to_string(&self.path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && lock.metadata()?.len() == 0 => {
                return Ok(Vec::new());
            }
            Err(e) => return Err(e.into()),
        };
        let file: LedgerFile = serde_json::from_str(&text)?;
        if file.version != 1 {
            bail!("it has version {}, and this lemmata knows 1", file.version);
        }
        let known = |v: f64| v.is_finite() && v >= 0.0;
        if let Some(r) = file.reservations.iter().find(|r| {
            !known(r.reserved_usd)
                || !known(r.hourly_usd)
                || !known(r.infra_hourly_usd)
                || !r.spent_usd.is_none_or(known)
        }) {
            bail!("launch {} has an amount that is not a cost", r.id);
        }
        Ok(file.reservations)
    }
}

fn committed(all: &[Reservation], scope: &str) -> f64 {
    all.iter()
        .filter(|r| r.scope == scope)
        .fold(0.0, |sum, r| sum + r.committed_usd())
}

/// The worst case of a launch: its whole time limit at its highest price.
pub(super) fn worst_case(
    id: String,
    opts: &super::DispatchOpts,
    region: &str,
    job_ids: Vec<String>,
    instance_type: &str,
    hourly_usd: f64,
    max_secs: u64,
) -> Reservation {
    Reservation {
        id,
        scope: opts.budget_scope.clone(),
        region: region.to_string(),
        job_ids,
        names: Vec::new(),
        instance_type: instance_type.to_string(),
        reserved_usd: worst_case_usd(hourly_usd, max_secs),
        hourly_usd,
        infra_hourly_usd: INFRA_OVERHEAD_HOURLY_USD,
        max_secs,
        created_at: now_secs(),
        state: ReservationState::Reserved,
        instance_id: None,
        launched_at: None,
        spent_usd: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::DispatchOpts;

    fn temp_ledger(name: &str) -> BudgetLedger {
        let dir =
            std::env::temp_dir().join(format!("lemmata_budget_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        BudgetLedger::new(dir.join(".budget_reservations.json"))
    }

    /// One synthetic hour at `usd`, without infrastructure overhead, for ledger locking tests.
    fn hour(id: &str, usd: f64) -> Reservation {
        let opts = DispatchOpts::default();
        let mut r = worst_case(
            id.into(),
            &opts,
            "us-west-2",
            vec![],
            "g6.xlarge",
            usd,
            3600 - BOOT_SECS,
        );
        r.infra_hourly_usd = 0.0;
        r.reserved_usd = usd;
        r
    }

    #[test]
    fn worst_case_and_settle_include_ebs_and_ipv4_overhead() {
        let g6 = 0.8048;
        let est = worst_case_usd(g6, 3600 - BOOT_SECS);
        let pct = (est - g6) / g6 * 100.0;
        assert!(
            (1.5..=3.0).contains(&pct),
            "expected ~2% EBS+IPv4 overhead, got {pct:.2}% (${est:.5})"
        );
        let ledger = temp_ledger("infra_overhead");
        let opts = DispatchOpts::default();
        let r = worst_case(
            "l-infra".into(),
            &opts,
            "us-west-2",
            vec!["job-1".into()],
            "g6.xlarge",
            g6,
            3600 - BOOT_SECS,
        );
        assert!((r.reserved_usd - est).abs() < 1e-12);
        assert!((r.infra_hourly_usd - INFRA_OVERHEAD_HOURLY_USD).abs() < 1e-12);
        ledger.reserve(r, Some(1.0)).unwrap();
        ledger.begin_launch("l-infra").unwrap();
        ledger.launched("l-infra", "i-1", now_secs(), 0.42).unwrap();
        let settled = ledger.settle("l-infra", Some(3600)).unwrap();
        assert!(
            (settled - (0.42 + INFRA_OVERHEAD_HOURLY_USD)).abs() < 1e-9,
            "{settled}"
        );
    }

    #[test]
    fn eight_threads_never_pass_the_budget_together() {
        let ledger = temp_ledger("threads");
        let won = std::thread::scope(|s| {
            let runs: Vec<_> = (0..8)
                .map(|i| {
                    let ledger = &ledger;
                    s.spawn(move || {
                        ledger
                            .reserve(hour(&format!("l{i}"), 1.0), Some(3.0))
                            .is_ok()
                    })
                })
                .collect();
            runs.into_iter()
                .map(|r| r.join().unwrap())
                .filter(|ok| *ok)
                .count()
        });
        assert_eq!(won, 3);
        assert_eq!(ledger.committed_usd("default").unwrap(), 3.0);
        assert_eq!(ledger.reservations().unwrap().len(), 3);
    }

    /// The same race between processes: this test starts itself eight times as a child.
    #[test]
    fn eight_processes_never_pass_the_budget_together() {
        const CHILD: &str = "LEMMATA_TEST_BUDGET_CHILD";
        if let Ok(arg) = std::env::var(CHILD) {
            let (path, id) = arg.split_once('|').unwrap();
            let won = BudgetLedger::new(path)
                .reserve(hour(id, 1.0), Some(3.0))
                .is_ok();
            println!("child won={won}");
            return;
        }
        let ledger = temp_ledger("processes");
        let children: Vec<_> = (0..8)
            .map(|i| {
                std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "--nocapture"])
                    .arg("provider::budget::tests::eight_processes_never_pass_the_budget_together")
                    .env(CHILD, format!("{}|p{i}", ledger.path().display()))
                    .stdout(std::process::Stdio::piped())
                    .spawn()
                    .unwrap()
            })
            .collect();
        let won = children
            .into_iter()
            .map(|c| String::from_utf8(c.wait_with_output().unwrap().stdout).unwrap())
            .filter(|out| out.contains("child won=true"))
            .count();
        assert_eq!(won, 3);
        assert_eq!(ledger.committed_usd("default").unwrap(), 3.0);
    }

    /// Each process may have looked at the ledger before another one reserved.
    #[test]
    fn a_job_has_one_open_launch() {
        let ledger = temp_ledger("names");
        let launch = |id: &str, names: &[&str]| Reservation {
            names: names.iter().map(|n| n.to_string()).collect(),
            job_ids: names.iter().map(|n| format!("{n}-{id}")).collect(),
            ..hour(id, 1.0)
        };
        let won = std::thread::scope(|s| {
            let ids = ["l0", "l1", "l2", "l3", "l4", "l5", "l6", "l7"];
            let (ledger, launch) = (&ledger, &launch);
            let runs = ids.map(|id| {
                s.spawn(move || {
                    ledger
                        .reserve_jobs(launch(id, &["a"]), None, Some(&[]))
                        .is_ok()
                })
            });
            runs.into_iter()
                .map(|r| r.join().unwrap())
                .filter(|ok| *ok)
                .count()
        });
        assert_eq!(won, 1);
        let first = ledger.reservations().unwrap().remove(0);
        let again = |id: &str, ended: &[String]| {
            ledger.reserve_jobs(launch(id, &["b", "a"]), None, Some(ended))
        };
        let e = again("x", &[]).unwrap_err().to_string();
        assert!(e.contains(&format!("kill {}`", first.job_ids[0])), "{e}");
        // It ended, and its instance is kept for a while. The next launch still runs.
        again("y", &first.job_ids).unwrap();
        assert!(again("z", &first.job_ids).is_err());
        ledger.settle("y", None).unwrap();
        again("z", &first.job_ids).unwrap();
        assert_eq!(ledger.committed_usd("default").unwrap(), 3.0);
    }

    #[test]
    fn a_reservation_is_replaced_by_the_billed_time() {
        let ledger = temp_ledger("settle");
        ledger.reserve(hour("a", 2.0), Some(2.0)).unwrap();
        assert!(ledger.reserve(hour("b", 0.5), Some(2.0)).is_err());
        ledger.begin_launch("a").unwrap();
        // Spot costs less than the reserved On-Demand price.
        ledger.launched("a", "i", now_secs(), 0.6).unwrap();
        assert_eq!(ledger.committed_usd("default").unwrap(), 2.0);
        assert!(
            ledger.release("a").is_err(),
            "a running instance costs money"
        );
        let cost = ledger.settle("a", Some(600)).unwrap();
        assert!((cost - 0.1).abs() < 1e-9, "{cost}");
        // A second settlement changes nothing.
        assert_eq!(ledger.settle("a", None).unwrap(), cost);
        ledger.reserve(hour("b", 0.5), Some(2.0)).unwrap();
        // Another scope has a budget of its own.
        let other = Reservation {
            scope: "climb".into(),
            ..hour("c", 2.0)
        };
        ledger.reserve(other, Some(2.0)).unwrap();
        // AWS bills at least a minute. An unknown time costs the full reservation.
        ledger.begin_launch("b").unwrap();
        ledger.launched("b", "i", now_secs(), 0.6).unwrap();
        assert!((ledger.settle("b", Some(1)).unwrap() - 0.01).abs() < 1e-9);
        assert_eq!(ledger.settle("c", None).unwrap(), 2.0);
    }

    #[test]
    fn a_crash_never_frees_budget() {
        let ledger = temp_ledger("crash");
        ledger.reserve(hour("a", 1.0), Some(1.0)).unwrap();
        ledger.begin_launch("a").unwrap();
        // The process stopped here, between the launch and its record: the amount stays held.
        let again = BudgetLedger::new(ledger.path());
        assert!(again.reserve(hour("b", 1.0), Some(1.0)).is_err());
        // A process that slept while its reservation was released cannot launch any more.
        again.release("a").unwrap();
        assert!(ledger.begin_launch("a").is_err());
        again.reserve(hour("b", 1.0), Some(1.0)).unwrap();
    }

    #[test]
    fn a_ledger_that_cannot_be_read_stops_every_launch() {
        let ledger = temp_ledger("corrupt");
        ledger.reserve(hour("a", 1.0), None).unwrap();
        let good = std::fs::read_to_string(ledger.path()).unwrap();
        for bad in [
            "",
            "{",
            "[]",
            &good.replace("\"version\": 1", "\"version\": 2"),
            &good.replace("\"reserved_usd\": 1.0", "\"reserved_usd\": -5.0"),
            &good.replace("\"reserved_usd\": 1.0", "\"reserved_usd\": null"),
        ] {
            std::fs::write(ledger.path(), bad).unwrap();
            let e = ledger.reserve(hour("b", 0.1), Some(100.0)).unwrap_err();
            assert!(format!("{e:#}").contains("nothing is launched"), "{e:#}");
            assert_eq!(std::fs::read_to_string(ledger.path()).unwrap(), bad);
        }
        // Deleting the file alone does not reset the budget.
        std::fs::remove_file(ledger.path()).unwrap();
        assert!(ledger.reserve(hour("b", 0.1), Some(100.0)).is_err());
        std::fs::write(ledger.path(), good).unwrap();
        ledger.reserve(hour("b", 0.1), Some(100.0)).unwrap();
    }

    #[test]
    fn an_unknown_cost_is_refused() {
        let ledger = temp_ledger("unknown");
        for usd in [f64::NAN, f64::INFINITY, 0.0, -1.0] {
            assert!(ledger.reserve(hour("a", usd), None).is_err(), "{usd}");
        }
        for limit in [f64::NAN, -1.0] {
            assert!(ledger.reserve(hour("a", 1.0), Some(limit)).is_err());
        }
        assert!(ledger.reservations().unwrap().is_empty());
    }
}
