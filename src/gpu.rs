//! `lemmata gpu doctor` and `lemmata gpu setup`: what an NVIDIA GPU host has, and the one-time
//! setup for training on it. Everything runs through the host's own tools (`nvidia-smi`, `df`,
//! `curl`, `uv`), so lemmata links no extra crates.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};
use serde::Serialize;

use crate::engine::cache::uv_run;
use crate::engine::cache_dir;
use crate::finetune::{CudaBackend, shared_train_py};
use crate::model::native::NO_CUDA;
use crate::model::{HfCli, hub::Hub};

/// One GPU, as `nvidia-smi` reports it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Gpu {
    pub index: u32,
    pub name: String,
    pub memory_mib: u64,
    pub driver_version: String,
    pub compute_capability: String,
}

/// Settings that suit a GPU.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Advice {
    /// Training precision `train.py` picks on this GPU.
    pub precision: &'static str,
    /// PyTorch wheels for `finetune prepare --cuda`.
    pub cuda_wheels: CudaBackend,
    /// A training micro-batch (`finetune prepare --batch-size`) that fits its memory.
    pub train_batch_size: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Disk {
    pub path: PathBuf,
    pub mount: String,
    pub free_gib: f64,
    /// Whether this user can write the caches there (`<path>/lemmata`, or `<path>` itself).
    pub writable: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Ec2 {
    pub instance_type: String,
    /// `spot` or `on-demand`.
    pub lifecycle: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Check {
    pub ok: bool,
    pub detail: String,
}

/// Everything `gpu doctor` checks.
#[derive(Debug, Clone, Serialize)]
pub struct Doctor {
    pub gpus: Vec<Gpu>,
    /// The highest CUDA version the driver supports.
    pub driver_cuda_version: Option<String>,
    /// Whether this lemmata binary runs models on the GPU, and why not.
    pub lemmata_cuda: Check,
    pub uv: Option<String>,
    pub hf_cli: Option<String>,
    /// A Hugging Face token was found. It is not checked with the Hub.
    pub hf_auth: bool,
    pub disks: Vec<Disk>,
    /// Instance storage that `gpu setup` would put caches on.
    pub scratch_dir: Option<PathBuf>,
    pub ec2: Option<Ec2>,
    pub advice: Option<Advice>,
}

/// Where AWS GPU instances mount their NVMe instance storage.
const SCRATCH_DIRS: [&str; 4] = ["/opt/dlami/nvme", "/mnt/nvme", "/scratch", "/mnt"];

/// Parses `nvidia-smi --query-gpu=index,name,memory.total,driver_version,compute_cap
/// --format=csv,noheader,nounits`.
pub fn parse_gpus(csv: &str) -> Vec<Gpu> {
    csv.lines()
        .filter_map(|line| {
            let f: Vec<&str> = line.split(',').map(str::trim).collect();
            let [index, name, memory, driver, cap] = f[..] else {
                return None;
            };
            Some(Gpu {
                index: index.parse().ok()?,
                name: name.to_string(),
                memory_mib: memory.parse().ok()?,
                driver_version: driver.to_string(),
                compute_capability: cap.to_string(),
            })
        })
        .collect()
}

/// The `CUDA Version: 12.8` in `nvidia-smi`'s banner.
pub fn parse_driver_cuda_version(banner: &str) -> Option<String> {
    let rest = banner.split("CUDA Version:").nth(1)?;
    rest.split_whitespace().next().map(str::to_string)
}

/// The free space line of `df -Pk <path>`.
pub fn parse_df(out: &str, path: &Path) -> Option<Disk> {
    let f: Vec<&str> = out.lines().nth(1)?.split_whitespace().collect();
    // Filesystem, 1024-blocks, Used, Available, Capacity, Mounted on (which may hold spaces).
    if f.len() < 6 {
        return None;
    }
    Some(Disk {
        path: path.to_path_buf(),
        mount: f[5..].join(" "),
        free_gib: f[3].parse::<f64>().ok()? / (1024.0 * 1024.0),
        writable: true,
    })
}

pub fn advise(gpu: &Gpu) -> Advice {
    let cap: f64 = gpu.compute_capability.parse().unwrap_or(0.0);
    let driver: u32 = gpu
        .driver_version
        .split('.')
        .next()
        .and_then(|m| m.parse().ok())
        .unwrap_or(0);
    Advice {
        precision: if cap >= 8.0 { "bf16" } else { "fp16" },
        // Blackwell needs CUDA 12.8+; drivers from 575 run CUDA 12.9 natively.
        cuda_wheels: if cap >= 10.0 || driver >= 575 {
            CudaBackend::Cu129
        } else {
            CudaBackend::Cu126
        },
        train_batch_size: match gpu.memory_mib / 1024 {
            0..=20 => 8,
            21..=40 => 16,
            41..=60 => 32,
            _ => 64,
        },
    }
}

/// PyTorch wheels for these GPUs: the first one's advice, or CPU wheels without a GPU.
pub fn wheels_for(gpus: &[Gpu]) -> CudaBackend {
    gpus.first()
        .map_or(CudaBackend::Cpu, |g| advise(g).cuda_wheels)
}

/// Stdout of a command that succeeded.
fn output(argv: &[&str]) -> Option<String> {
    let out = Command::new(argv[0])
        .args(&argv[1..])
        .stderr(Stdio::null())
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// True when `CUDA_VISIBLE_DEVICES` is explicitly set to empty or a sentinel that hides all GPUs.
pub fn cuda_hidden_by_env() -> bool {
    match std::env::var("CUDA_VISIBLE_DEVICES") {
        Ok(val) => {
            let t = val.trim();
            t.is_empty()
                || t == "-1"
                || t.eq_ignore_ascii_case("none")
                || t.eq_ignore_ascii_case("nodevfiles")
        }
        Err(_) => false,
    }
}

pub fn gpus() -> Vec<Gpu> {
    if cuda_hidden_by_env() {
        return Vec::new();
    }
    output(&[
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,driver_version,compute_cap",
        "--format=csv,noheader,nounits",
    ])
    .map(|csv| parse_gpus(&csv))
    .unwrap_or_default()
}

/// Whether this binary computes on CUDA GPU 0, checked with a real tensor.
pub fn lemmata_cuda() -> Result<String, String> {
    use candle_core::{DType, Device, Tensor};
    if !candle_core::utils::cuda_is_available() {
        return Err(NO_CUDA.into());
    }
    let dev = Device::new_cuda(0).map_err(|e| e.to_string())?;
    let sum = Tensor::ones((256, 256), DType::F32, &dev)
        .and_then(|t| t.sum_all())
        .and_then(|t| t.to_scalar::<f32>())
        .map_err(|e| e.to_string())?;
    if sum == 65536.0 {
        Ok("CUDA:0 runs tensors".into())
    } else {
        Err(format!("CUDA:0 summed 256x256 ones to {sum}"))
    }
}

fn disk(path: &Path) -> Option<Disk> {
    let mut disk = parse_df(&output(&["df", "-Pk", path.to_str()?])?, path)?;
    disk.writable = can_write(path);
    Some(disk)
}

/// Whether this user can write `<dir>/lemmata`, or create it.
fn can_write(dir: &Path) -> bool {
    let target = dir.join("lemmata");
    let target = if target.is_dir() {
        target
    } else {
        dir.to_path_buf()
    };
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        std::ffi::CString::new(target.as_os_str().as_bytes())
            // SAFETY: `access` only reads the NUL-terminated path.
            .is_ok_and(|p| unsafe { libc::access(p.as_ptr(), libc::W_OK) } == 0)
    }
    #[cfg(not(unix))]
    {
        std::fs::metadata(&target).is_ok_and(|m| !m.permissions().readonly())
    }
}

/// The first instance-storage directory mounted apart from `/` that this user can write to, or
/// else the first one, so `gpu setup` can say how to make it writable.
fn scratch_dir(disks: &[Disk]) -> Option<&Disk> {
    let root = disks.iter().find(|d| d.path == Path::new("/"))?;
    let mut apart = disks
        .iter()
        .filter(|d| d.path != Path::new("/") && d.mount != root.mount);
    let first = apart.clone().next()?;
    Some(apart.find(|d| d.writable).unwrap_or(first))
}

/// The command that gives this user a cache directory on root-owned instance storage.
fn make_writable(dir: &Path) -> String {
    format!(
        "sudo install -d -o \"$USER\" {}",
        dir.join("lemmata").display()
    )
}

/// Instance type and lifecycle from the EC2 metadata service (IMDSv2), off EC2 nothing.
fn ec2() -> Option<Ec2> {
    let imds = "http://169.254.169.254/latest";
    let token = output(&[
        "curl",
        "-sf",
        "-m",
        "1",
        "-X",
        "PUT",
        &format!("{imds}/api/token"),
        "-H",
        "X-aws-ec2-metadata-token-ttl-seconds: 60",
    ])?;
    let header = format!("X-aws-ec2-metadata-token: {token}");
    let get = |key: &str| {
        output(&[
            "curl",
            "-sf",
            "-m",
            "1",
            "-H",
            &header,
            &format!("{imds}/meta-data/{key}"),
        ])
    };
    Some(Ec2 {
        instance_type: get("instance-type")?,
        lifecycle: get("instance-life-cycle").unwrap_or_else(|| "on-demand".into()),
    })
}

pub fn doctor() -> Doctor {
    let gpus = gpus();
    let disks: Vec<Disk> = std::iter::once("/")
        .chain(SCRATCH_DIRS)
        .map(Path::new)
        .filter(|p| p.is_dir())
        .filter_map(disk)
        .collect();
    Doctor {
        driver_cuda_version: output(&["nvidia-smi"])
            .as_deref()
            .and_then(parse_driver_cuda_version),
        lemmata_cuda: match lemmata_cuda() {
            Ok(detail) => Check { ok: true, detail },
            Err(detail) => Check { ok: false, detail },
        },
        uv: output(&["uv", "--version"]),
        hf_cli: HfCli::detect().ok().map(|cli| cli.to_string()),
        hf_auth: Hub::from_env().is_ok_and(|hub| hub.has_token()),
        scratch_dir: scratch_dir(&disks).map(|d| d.path.clone()),
        disks,
        ec2: ec2(),
        advice: gpus.first().map(advise),
        gpus,
    }
}

pub fn print_doctor(d: &Doctor) {
    use crate::ui::term::{Cell, Column, Report, Table, Verdict, WarningBag};

    let mut table = Table::new([
        Column::left("Check"),
        Column::left("Status"),
        Column::left("Details"),
    ]);
    let mut warnings = WarningBag::new();

    if d.gpus.is_empty() {
        table.row([
            Cell::text("GPU"),
            Cell::status(Verdict::Warn, "none"),
            Cell::text("nvidia-smi missing or sees no GPU"),
        ]);
    } else {
        for g in &d.gpus {
            table.row([
                Cell::text(format!("GPU {}", g.index)),
                Cell::status(Verdict::Pass, "ready"),
                Cell::text(format!(
                    "{} ({:.0} GiB, sm_{}, drv {})",
                    g.name,
                    g.memory_mib as f64 / 1024.0,
                    g.compute_capability,
                    g.driver_version
                )),
            ]);
        }
    }
    if let Some(v) = &d.driver_cuda_version {
        table.row([
            Cell::text("Driver CUDA"),
            Cell::status(Verdict::Pass, "ok"),
            Cell::text(format!("CUDA {v}")),
        ]);
    }
    table.row([
        Cell::text("lemmata CUDA"),
        if d.lemmata_cuda.ok {
            Cell::status(Verdict::Pass, "ok")
        } else {
            Cell::status(Verdict::Warn, "check")
        },
        Cell::text(&d.lemmata_cuda.detail),
    ]);
    table.row([
        Cell::text("uv"),
        if d.uv.is_some() {
            Cell::status(Verdict::Pass, "ok")
        } else {
            Cell::status(Verdict::Warn, "missing")
        },
        Cell::text(d.uv.as_deref().unwrap_or("missing (run lemmata gpu setup)")),
    ]);
    table.row([
        Cell::text("HF CLI"),
        if d.hf_cli.is_some() {
            Cell::status(Verdict::Pass, "ok")
        } else {
            Cell::status(Verdict::Warn, "missing")
        },
        Cell::text(d.hf_cli.as_deref().unwrap_or("missing (needed for --hf)")),
    ]);
    table.row([
        Cell::text("HF token"),
        if d.hf_auth {
            Cell::status(Verdict::Pass, "set")
        } else {
            Cell::status(Verdict::Warn, "unset")
        },
        Cell::text(if d.hf_auth {
            "found"
        } else {
            "public models only; set HF_TOKEN for gated"
        }),
    ]);
    for disk in &d.disks {
        table.row([
            Cell::text(format!("Disk {}", disk.path.display())),
            Cell::status(Verdict::Pass, "ok"),
            Cell::text(format!("{:.0} GiB free on {}", disk.free_gib, disk.mount)),
        ]);
    }
    let writable = |dir: &PathBuf| d.disks.iter().any(|x| &x.path == dir && x.writable);
    match &d.scratch_dir {
        Some(dir) if writable(dir) => {
            table.row([
                Cell::text("Scratch disk"),
                Cell::status(Verdict::Pass, "ok"),
                Cell::text(dir.display().to_string()),
            ]);
        }
        Some(dir) => {
            table.row([
                Cell::text("Scratch disk"),
                Cell::status(Verdict::Warn, "ro"),
                Cell::text(format!("{} not writable", dir.display())),
            ]);
            warnings.push(format!(
                "Instance storage {} is not writable; run `{}`.",
                dir.display(),
                make_writable(dir)
            ));
        }
        None => {
            table.row([
                Cell::text("Scratch disk"),
                Cell::status(Verdict::Warn, "none"),
                Cell::text("caches stay on root volume"),
            ]);
        }
    }
    if let Some(ec2) = &d.ec2 {
        table.row([
            Cell::text("EC2"),
            Cell::status(Verdict::Pass, "ok"),
            Cell::text(format!("{} ({})", ec2.instance_type, ec2.lifecycle)),
        ]);
    }

    let (verdict, headline) = if let Some(g) = d.gpus.first() {
        (
            Verdict::Pass,
            format!(
                "GPU host ready: {} ({:.0} GiB, {} GPU(s)).",
                g.name,
                g.memory_mib as f64 / 1024.0,
                d.gpus.len()
            ),
        )
    } else {
        (
            Verdict::Warn,
            "No local NVIDIA GPU detected (CPU / remote training available).".to_string(),
        )
    };

    let mut rep = Report::status(verdict, headline)
        .table(table)
        .warnings(warnings);
    if let Some(a) = &d.advice {
        rep = rep.note(format!(
            "Recommended flags: --cuda {} --batch-size {} ({}).",
            a.cuda_wheels.as_str(),
            a.train_batch_size,
            a.precision
        ));
    }
    if d.gpus.is_empty() {
        rep = rep.next_cmd("lemmata provider aws status");
    } else if d.uv.is_none() || !d.lemmata_cuda.ok {
        rep = rep.next_cmd("lemmata gpu setup");
    } else if let Some(a) = &d.advice {
        rep = rep.next_cmd(format!(
            "lemmata finetune run --split-dir splits --schema schema.json -c multilingual --cuda {} --batch-size {} --out runs/ft",
            a.cuda_wheels.as_str(),
            a.train_batch_size
        ));
    }
    let _ = rep.print();
}

pub struct SetupOptions {
    /// Instance storage for the caches. Default: the first one `gpu doctor` finds.
    pub scratch_dir: Option<PathBuf>,
    /// Pre-install train.py's Python packages and check that PyTorch sees the GPU.
    pub warm_uv: bool,
    pub dry_run: bool,
}

/// The cache variables `gpu setup` writes to `.env.lemmata`.
pub fn cache_env(scratch: &Path) -> Vec<(&'static str, PathBuf)> {
    let root = scratch.join("lemmata");
    vec![
        // Not HF_HOME, which would also move the saved Hugging Face token.
        ("HF_HUB_CACHE", root.join("hf")),
        ("UV_CACHE_DIR", root.join("uv")),
        ("LEMMATA_CACHE_DIR", root.join("cache")),
    ]
}

/// The contents of `.env.lemmata`: the cache variables, and `uv_dir` on PATH when uv was just
/// installed there and the shell does not find it yet.
fn env_file(env: &[(&str, PathBuf)], uv_dir: Option<&Path>) -> String {
    let mut file =
        String::from("# Written by `lemmata gpu setup`. Load with: source .env.lemmata\n");
    if let Some(dir) = uv_dir {
        file.push_str(&format!("export PATH=\"{}:$PATH\"\n", dir.display()));
    }
    for (key, path) in env {
        file.push_str(&format!("export {key}=\"{}\"\n", path.display()));
    }
    file
}

const UV_INSTALL: &str = "curl -LsSf https://astral.sh/uv/install.sh | sh";

pub fn setup(opts: &SetupOptions) -> Result<()> {
    let say = |what: &str| {
        if opts.dry_run {
            println!("[dry run] {what}");
        } else {
            println!("==> {what}");
        }
    };
    let gpus = gpus();
    if gpus.is_empty() {
        if !opts.dry_run {
            bail!(
                "No NVIDIA GPU found (`nvidia-smi` is missing or sees no GPU). `gpu setup` is for GPU hosts."
            );
        }
        println!(
            "[dry run] No NVIDIA GPU found here; on a GPU host, setup also checks lemmata's and PyTorch's CUDA"
        );
    }

    // 1. uv runs train.py and, through uvx, the Hugging Face CLI. Its installer puts it in
    // ~/.local/bin, which this shell may not have on PATH: then .env.lemmata adds it.
    let mut uv = "uv".to_string();
    let mut uv_dir = None;
    if output(&["uv", "--version"]).is_none() {
        let home = std::env::var_os("HOME").context("HOME is not set")?;
        let local = Path::new(&home).join(".local/bin");
        if !local.join("uv").is_file() {
            say(&format!("Install uv: {UV_INSTALL}"));
            if !opts.dry_run {
                let ok = Command::new("sh")
                    .args(["-c", UV_INSTALL])
                    .status()?
                    .success();
                if !ok {
                    bail!("Installing uv failed. Run `{UV_INSTALL}` yourself, then retry.");
                }
            }
        }
        uv = local.join("uv").to_string_lossy().into_owned();
        uv_dir = Some(local);
    }

    // 2. Caches on instance storage, so model and wheel downloads do not fill the root volume.
    let disks: Vec<Disk> = std::iter::once("/")
        .chain(SCRATCH_DIRS)
        .map(Path::new)
        .filter(|p| p.is_dir())
        .filter_map(disk)
        .collect();
    // The shell that loads .env.lemmata can be in another folder.
    let scratch = opts.scratch_dir.as_deref().map(std::path::absolute);
    let mut scratch = scratch.transpose().context("Cannot use --nvme-dir")?;
    if scratch.is_none() {
        match scratch_dir(&disks) {
            Some(d) if d.writable => scratch = Some(d.path.clone()),
            Some(d) => crate::ui::warn(&format!(
                "Instance storage {} is not writable by you, so the caches stay on the root volume. To use it, run `{}` and then `lemmata gpu setup` again.",
                d.path.display(),
                make_writable(&d.path)
            )),
            None => say("No instance storage found: the caches stay on the root volume"),
        }
    }
    let env = scratch.as_deref().map(cache_env).unwrap_or_default();
    if let Some(dir) = &scratch {
        say(&format!(
            "Put the Hugging Face, uv, and lemmata caches under {} and write .env.lemmata",
            dir.join("lemmata").display()
        ));
    }
    if (scratch.is_some() || uv_dir.is_some()) && !opts.dry_run {
        for (_, path) in &env {
            std::fs::create_dir_all(path).with_context(|| {
                format!(
                    "Cannot create {}. Try `{}`",
                    path.display(),
                    make_writable(scratch.as_deref().unwrap_or(path))
                )
            })?;
        }
        std::fs::write(".env.lemmata", env_file(&env, uv_dir.as_deref()))
            .context("Cannot write .env.lemmata")?;
        println!("    Load it in each shell with: source .env.lemmata");
    }

    // 3. lemmata's own CUDA kernels.
    if !opts.dry_run {
        match lemmata_cuda() {
            Ok(msg) => println!(
                "{}",
                crate::ui::term::pass(
                    &format!("lemmata CUDA: {msg}"),
                    crate::ui::term::ColorMode::for_stdout()
                )
            ),
            Err(e) => crate::ui::warn(&format!("lemmata CUDA: {e}")),
        }
    }

    // 4. Install train.py's packages where `finetune run` looks for them, and check that PyTorch
    // sees the GPU.
    if opts.warm_uv {
        let wheels = wheels_for(&gpus);
        say(&format!(
            "Install train.py's packages ({} wheels) and check that PyTorch sees the GPU",
            wheels.as_str()
        ));
        if !opts.dry_run {
            let cache = env.iter().find(|(key, _)| *key == "LEMMATA_CACHE_DIR");
            let cache = cache.map_or_else(cache_dir, |(_, dir)| dir.clone());
            let status = uv_run(&uv, &[], &shared_train_py(&cache, wheels)?)?
                .arg("--check-cuda")
                .envs(env.iter().map(|(k, v)| (*k, v.as_os_str())))
                .status()
                .with_context(|| format!("Cannot run {uv}"))?;
            if !status.success() {
                bail!(
                    "PyTorch could not use the GPU (see above). Check the driver with `nvidia-smi`."
                );
            }
        }
    }
    let next = "lemmata finetune run --split-dir splits --schema schema.json -c multilingual --out runs/ft";
    if opts.dry_run {
        println!("[dry run] Next: {next}");
    } else {
        crate::ui::term::Report::status(crate::ui::term::Verdict::Pass, "GPU host ready.")
            .next_cmd(next)
            .print()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const L4: &str = "0, NVIDIA L4, 23034, 570.133.20, 8.9";

    #[test]
    fn nvidia_smi_rows_parse_and_bad_rows_are_skipped() {
        let gpus = parse_gpus(&format!(
            "{L4}\n1, Tesla T4, 15360, 550.54.15, 7.5\ngarbage\n"
        ));
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "NVIDIA L4");
        assert_eq!(gpus[0].memory_mib, 23034);
        assert_eq!(gpus[1].compute_capability, "7.5");
        assert!(parse_gpus("").is_empty());
    }

    #[test]
    fn advice_follows_compute_capability_driver_and_memory() {
        let l4 = advise(&parse_gpus(L4)[0]);
        assert_eq!(
            (l4.precision, l4.cuda_wheels, l4.train_batch_size),
            ("bf16", CudaBackend::Cu126, 16)
        );
        let t4 = advise(&parse_gpus("0, Tesla T4, 15360, 535.183.01, 7.5")[0]);
        assert_eq!(
            (t4.precision, t4.cuda_wheels, t4.train_batch_size),
            ("fp16", CudaBackend::Cu126, 8)
        );
        let h100 = advise(&parse_gpus("0, NVIDIA H100 80GB HBM3, 81559, 580.65.06, 9.0")[0]);
        assert_eq!(
            (h100.cuda_wheels, h100.train_batch_size),
            (CudaBackend::Cu129, 64)
        );
        assert_eq!(wheels_for(&[]), CudaBackend::Cpu);
        let b200 = advise(&parse_gpus("0, NVIDIA B200, 183359, 570.86.10, 10.0")[0]);
        assert_eq!(b200.cuda_wheels, CudaBackend::Cu129);
    }

    #[test]
    fn driver_cuda_version_and_df_parse() {
        let banner =
            "| NVIDIA-SMI 570.133.20   Driver Version: 570.133.20   CUDA Version: 12.8     |";
        assert_eq!(parse_driver_cuda_version(banner).as_deref(), Some("12.8"));
        assert_eq!(parse_driver_cuda_version("no banner"), None);
        let df = "Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/nvme1n1 230000000 1000 209715200 1% /opt/dlami/nvme\n";
        let d = parse_df(df, Path::new("/opt/dlami/nvme")).unwrap();
        assert_eq!(d.mount, "/opt/dlami/nvme");
        assert!((d.free_gib - 200.0).abs() < 1e-9);
        let root = parse_df(
            "Filesystem 1024-blocks Used Available Capacity Mounted on\n/dev/root 1 1 1048576 1% /\n",
            Path::new("/"),
        )
        .unwrap();
        // `/mnt` on the root filesystem is not instance storage.
        let mnt_on_root = Disk {
            path: "/mnt".into(),
            mount: "/".into(),
            free_gib: 1.0,
            writable: true,
        };
        assert!(scratch_dir(&[root.clone(), mnt_on_root.clone()]).is_none());
        assert_eq!(
            scratch_dir(&[root, mnt_on_root, d]).map(|d| d.path.clone()),
            Some(PathBuf::from("/opt/dlami/nvme"))
        );
    }

    #[test]
    fn unwritable_instance_storage_is_passed_over() {
        let disk = |path: &str, mount: &str, writable: bool| Disk {
            path: path.into(),
            mount: mount.into(),
            free_gib: 100.0,
            writable,
        };
        let root = disk("/", "/", false);
        let nvme = disk("/opt/dlami/nvme", "/opt/dlami/nvme", false);
        let mnt = disk("/mnt", "/mnt", true);
        let all = [root.clone(), nvme.clone(), mnt];
        assert_eq!(scratch_dir(&all).unwrap().path, Path::new("/mnt"));
        // Nothing writable: the first one, so setup can say how to fix it.
        let unwritable = [root, nvme];
        let pick = scratch_dir(&unwritable).unwrap();
        assert_eq!(pick.path, Path::new("/opt/dlami/nvme"));
        assert!(!pick.writable);
    }

    #[test]
    fn env_file_puts_a_freshly_installed_uv_on_path() {
        let env = cache_env(Path::new("/opt/dlami/nvme"));
        let file = env_file(&env, Some(Path::new("/home/ubuntu/.local/bin")));
        assert!(file.contains("export PATH=\"/home/ubuntu/.local/bin:$PATH\"\n"));
        assert!(file.contains("export HF_HUB_CACHE=\"/opt/dlami/nvme/lemmata/hf\"\n"));
        assert!(!env_file(&env, None).contains("PATH"));
    }

    #[test]
    fn caches_go_under_the_scratch_dir() {
        let env = cache_env(Path::new("/opt/dlami/nvme"));
        let keys: Vec<&str> = env.iter().map(|(k, _)| *k).collect();
        // HF_HUB_CACHE, not HF_HOME: HF_HOME would also move the saved Hugging Face token.
        assert_eq!(keys, ["HF_HUB_CACHE", "UV_CACHE_DIR", "LEMMATA_CACHE_DIR"]);
        assert!(
            env.iter()
                .all(|(_, p)| p.starts_with("/opt/dlami/nvme/lemmata"))
        );
    }
}
