//! `lemmata gpu`.

use anyhow::Result;

use lemmata::cli::{GpuArgs, GpuCommands};

pub fn handle_gpu(args: GpuArgs) -> Result<()> {
    match args.action {
        GpuCommands::Doctor { json } => {
            let report = lemmata::gpu::doctor();
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                lemmata::gpu::print_doctor(&report);
            }
            Ok(())
        }
        GpuCommands::Setup {
            nvme_dir,
            no_warm_uv,
            dry_run,
        } => lemmata::gpu::setup(&lemmata::gpu::SetupOptions {
            scratch_dir: nvme_dir,
            warm_uv: !no_warm_uv,
            dry_run,
        }),
    }
}
