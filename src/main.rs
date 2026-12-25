#![allow(clippy::field_reassign_with_default, clippy::too_many_arguments)]

mod commands;

use anyhow::Result;
use clap::{CommandFactory, FromArgMatches};
use std::io::Write;

use lemmata::cli::{Cli, Commands, CompareCommand, CompletionsArgs};
use lemmata::datasource::trajectory::unhashed_script;
use lemmata::model::Checkpoint;

use commands::{
    attest::handle_attest,
    bench::handle_bench,
    cache::handle_cache,
    calibrate::handle_calibrate,
    classify::handle_classify,
    climb::handle_climb,
    compare::{handle_compare, handle_experiment},
    conformal::handle_conformal,
    dataset::handle_dataset,
    defer::handle_defer,
    ensemble::handle_ensemble,
    eval::handle_eval,
    explain::handle_explain,
    finetune::handle_finetune,
    gpu::handle_gpu,
    guide::handle_guide,
    models::{handle_download, handle_info, handle_inspect, handle_models},
    ood::handle_ood,
    probe::{handle_probe_fit, handle_probe_refresh},
    provider::handle_provider,
    schema::handle_schema,
    serve::handle_serve,
    taxonomy::handle_taxonomy,
    teacher::handle_teacher,
};

/// Whether `flag` was typed for this command: its value is no default, and not the environment's.
fn typed(mut args: &clap::ArgMatches, flag: &str) -> bool {
    while let Some((_, command)) = args.subcommand() {
        args = command;
    }
    args.try_contains_id(flag).is_ok()
        && args.value_source(flag) == Some(clap::parser::ValueSource::CommandLine)
}

/// What a shell reports for a program that a closed pipe ended. It is not 0: a gate that did not
/// finish must not pass under `pipefail`.
const CLOSED_PIPE: i32 = 141;

/// Whether `e` says that the reader of stdout is gone. A CSV writer has its own type of error.
fn is_closed_pipe(e: &anyhow::Error) -> bool {
    let io = match e.downcast_ref::<csv::Error>().map(csv::Error::kind) {
        Some(csv::ErrorKind::Io(io)) => Some(io),
        _ => e.downcast_ref::<std::io::Error>(),
    };
    io.is_some_and(|io| io.kind() == std::io::ErrorKind::BrokenPipe)
}

fn main() -> Result<()> {
    // `println!` panics when the reader of stdout is gone, as in `lemmata defer fit … | head -1`.
    // The default action of SIGPIPE would also end lemmata when a teacher or a worker stops early.
    let report = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic| {
        let said = panic.payload_as_str().unwrap_or_default();
        if said.starts_with("failed printing to stdout: Broken pipe") {
            std::process::exit(CLOSED_PIPE);
        }
        report(panic);
    }));
    // Without this variable, candle reads /proc/cpuinfo again for each matrix product on the CPU.
    // For the small ones of a probe, that takes longer than the product.
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        let threads = candle_core::utils::get_num_threads().to_string();
        // SAFETY: no other thread runs yet.
        unsafe { std::env::set_var("RAYON_NUM_THREADS", threads) };
    }
    let args = Cli::command().try_get_matches().unwrap_or_else(|error| {
        let Some(notice) = commands::removal_notice(&error) else {
            error.exit()
        };
        eprintln!("error: {notice}");
        std::process::exit(2)
    });
    let cli = Cli::from_arg_matches(&args).unwrap_or_else(|e| e.exit());
    // The default of `-c` gives way to the base an adapter names.
    lemmata::model::adapter::set_checkpoint_given(typed(&args, "checkpoint"));
    lemmata::model::adapter::set_allow_base_mismatch(cli.allow_base_mismatch);
    lemmata::model::native::set_backend(cli.backend);
    lemmata::model::native::set_device(cli.device);
    if typed(&args, "device") {
        lemmata::finetune::set_train_device(cli.device);
    }
    lemmata::model::home::set_models_dir(cli.models_dir.clone());
    let _ = commands::WORKER_OPTIONS.set(lemmata::model::worker::Options {
        trust_remote_code: cli.trust_remote_code,
        device: cli.device,
        ..Default::default()
    });
    lemmata::model::native::set_batch_size(cli.gpu_batch as usize);
    lemmata::model::native::set_max_len(cli.max_len.map(|n| n as usize));
    lemmata::model::remote::set_options(lemmata::model::remote::RemoteOptions {
        concurrency: cli.remote_concurrency as usize,
        timeout: std::time::Duration::from_secs(cli.remote_timeout),
        allow_http: cli.remote_allow_http,
        allow_in_files: cli.remote_allow_in_files,
    });
    let transform = lemmata::datasource::trajectory::ItemTransform {
        format: cli.trajectory_format,
        max_tool_chars: cli.max_tool_chars,
        preprocessor: cli.preprocessor.clone().filter(|c| !c.trim().is_empty()),
    };
    if let Some(script) = transform.preprocessor.as_deref().and_then(unhashed_script) {
        let direct = if script.contains('/') { "" } else { "./" };
        lemmata::ui::warn(&format!(
            "The --preprocessor SHA-256 does not cover {script}, so an edit to it goes unnoticed. Make it executable with a #! line, and start the command with {direct}{script}"
        ));
    }
    // The teacher pipeline reads split and pipeline files that hold the preprocessor's output
    // already; only its raw pool is preprocessed.
    let written_files = match &cli.command {
        Commands::Teacher(_) => true,
        Commands::Probe(p) => matches!(p.action, lemmata::cli::ProbeCommands::Refresh(_)),
        _ => false,
    };
    if written_files {
        lemmata::datasource::trajectory::set_item_transform_for_written_files(transform);
    } else {
        lemmata::datasource::trajectory::set_item_transform(transform);
    }
    if let Err(e) = run(cli) {
        if is_closed_pipe(&e) {
            std::process::exit(CLOSED_PIPE);
        }
        let e = lemmata::model::native::explain_full_gpu(e);
        // An error can quote a file or an answer of another machine, and a terminal obeys what it
        // is sent. A closed stderr changes nothing.
        for line in format!("Error: {e:?}").lines() {
            let _ = writeln!(std::io::stderr(), "{}", lemmata::ui::clean(line));
        }
        std::process::exit(1);
    }
    Ok(())
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Download(args) => {
            let new = match args.verify_only {
                true => "'lemmata models inspect <model>'",
                false => "'lemmata models download <model>'",
            };
            commands::deprecated("download", new);
            handle_download(args)
        }
        Commands::Serve(args) => handle_serve(args),
        Commands::Classify(args) => handle_classify(args),
        Commands::Compare(CompareCommand::Arena(args)) => handle_compare(args),
        Commands::Compare(CompareCommand::Paired(args)) => handle_experiment(args),
        Commands::Eval(args) => handle_eval(args, false),
        Commands::Test(args) => {
            commands::deprecated("test", "'lemmata eval'");
            handle_eval(args, false)
        }
        Commands::Report(args) => {
            commands::deprecated("report", "'lemmata eval --iterations 3 --warmup 2'");
            handle_eval(args, true)
        }
        Commands::Bench(args) => handle_bench(args),
        Commands::Info(args) => {
            let name = &args.checkpoint;
            let is_built_in =
                name.eq_ignore_ascii_case("all") || name.parse::<Checkpoint>().is_ok();
            // `models info` asks the Hub, and `info` never did.
            let new = if args.inspect_dir.is_some() || args.local_dir.is_some() {
                "'lemmata models inspect DIR'"
            } else if is_built_in {
                "'lemmata models list'"
            } else {
                "'lemmata models inspect <model>'"
            };
            commands::deprecated("info", new);
            handle_info(args)
        }
        Commands::Inspect(args) => {
            commands::deprecated("inspect", "'lemmata models inspect <model>'");
            handle_inspect(args)
        }
        Commands::Models(args) => handle_models(args),
        Commands::Explain(args) => handle_explain(args),
        Commands::Conformal(args) => handle_conformal(args),
        Commands::Schema(args) => handle_schema(args),
        Commands::Ensemble(args) => handle_ensemble(args),
        Commands::Cache(args) => handle_cache(args),
        Commands::Defer(args) => handle_defer(args),
        Commands::Attest(args) => handle_attest(args),
        Commands::Taxonomy(args) => handle_taxonomy(args),
        Commands::Calibrate(args) => handle_calibrate(args),
        Commands::Probe(args) => match args.action {
            lemmata::cli::ProbeCommands::Fit(fit) => handle_probe_fit(fit),
            lemmata::cli::ProbeCommands::Refresh(r) => handle_probe_refresh(r),
        },
        Commands::Ood(args) => handle_ood(args),
        Commands::Dataset(args) => handle_dataset(args),
        Commands::Finetune(args) => handle_finetune(args, cli.max_len),
        Commands::Gpu(args) => handle_gpu(args),
        Commands::Provider(args) => handle_provider(args),
        Commands::Experiment(args) => {
            commands::deprecated("experiment", "'lemmata compare --paired'");
            handle_experiment(args)
        }
        Commands::Teacher(args) => handle_teacher(args, cli.max_len),
        Commands::Climb(args) => handle_climb(args),
        Commands::Guide(args) => handle_guide(args),
        Commands::Completions(args) => handle_completions(args),
    }
}

/// The command without its hidden subcommands. clap_complete offers them like the others.
fn without_hidden(cmd: &clap::Command) -> clap::Command {
    // clap keeps names as `&'static str`, and the program ends after this.
    let keep = |s: &str| -> &'static str { s.to_string().leak() };
    let subcommands = cmd.get_subcommands().filter(|c| !c.is_hide_set());
    let mut shown = clap::Command::new(keep(cmd.get_name()))
        .version(cmd.get_version().map(keep))
        .visible_aliases(cmd.get_visible_aliases().map(keep).collect::<Vec<_>>())
        .args(cmd.get_arguments().cloned())
        .subcommands(subcommands.map(without_hidden));
    if let Some(about) = cmd.get_about() {
        shown = shown.about(about.clone());
    }
    shown
}

fn handle_completions(args: CompletionsArgs) -> Result<()> {
    use clap_complete::generate;

    let mut cmd = without_hidden(&Cli::command());
    let mut buf = Vec::new();
    generate(args.shell, &mut cmd, "lemmata", &mut buf);
    Ok(std::io::stdout().write_all(&buf)?)
}
