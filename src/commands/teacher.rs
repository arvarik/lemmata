//! `lemmata teacher`.

use std::path::Path;

use anyhow::Result;

use lemmata::engine::ledger::{LedgerRecord, record_run};

use super::probe::handle_probe_refresh;
use super::{keep_inputs, resolve_model_spec};

pub fn handle_teacher(args: lemmata::cli::TeacherArgs, max_len: Option<u32>) -> Result<()> {
    use lemmata::cli::TeacherCommands;
    match args.action {
        TeacherCommands::Select(a) => {
            let splits = ["train", "val", "cal", "test"];
            let splits = splits.map(|split| a.split_dir.join(format!("{split}.jsonl")));
            let mut inputs = vec![
                ("--unlabeled", Some(&*a.unlabeled)),
                ("--schema", Some(&*a.schema)),
                ("--probe", a.probe.as_deref()),
                ("--policy", a.policy.as_deref()),
                ("--conformal", a.conformal.as_deref()),
                ("--ood", a.ood.as_deref()),
                ("--ensemble", a.ensemble.as_deref().map(Path::new)),
            ];
            inputs.extend(splits.iter().map(|file| ("--split-dir", Some(&**file))));
            inputs.extend(a.exclude.iter().map(|file| ("--exclude", Some(&**file))));
            keep_inputs(&[("--output", Some(&*a.output))], &inputs)?;
            let summary =
                lemmata::teacher::select::run(&lemmata::teacher::select::SelectOptions {
                    unlabeled: a.unlabeled,
                    split_dir: a.split_dir,
                    schema: a.schema,
                    model: resolve_model_spec(&a.checkpoint, a.adapter.as_deref())?,
                    probe: a.probe,
                    policy: a.policy,
                    conformal: a.conformal,
                    ensemble: a.ensemble,
                    ood: a.ood,
                    only_flagged: a.only_flagged,
                    max_queries: a.max_queries,
                    near_dup_threshold: a.near_dup_threshold,
                    exclude: a.exclude,
                    output: a.output,
                })?;
            println!(
                "🧑‍🏫 Queued {} of {} pool items in {} ({} already in a split, {} near-duplicates). Flagged: {:?}",
                summary.queued,
                summary.pool_rows,
                summary.output.display(),
                summary.excluded.values().sum::<usize>(),
                summary.near_duplicates,
                summary.flagged
            );
        }
        TeacherCommands::Label(a) => {
            use lemmata::teacher::label::{LabelOptions, run};
            let inputs = [
                ("--queue", Some(&*a.queue)),
                ("--schema", Some(&*a.schema)),
                ("--audit-val", a.audit_val.as_deref()),
            ];
            keep_inputs(&[("--output", Some(&*a.output))], &inputs)?;
            let summary = run(&LabelOptions {
                queue: a.queue.clone(),
                schema: a.schema,
                teacher: a.who.teacher(),
                max_teacher_usd: a.max_teacher_usd,
                retry_errors: a.retry_errors,
                min_teacher_confidence: a.min_teacher_confidence,
                audit_val: a.audit_val,
                audit_val_sample: a.audit_val_sample,
                min_teacher_val_acc: a.min_teacher_val_acc,
                round: a.round,
                output: a.output.clone(),
                audit_cache_dir: a.audit_cache_dir,
            })?;
            if let Some(audit) = &summary.audit {
                println!(
                    "🔎 Val audit{}: accuracy {:.3} on {} rows, kappa {:?}",
                    if audit.cached { " (cached)" } else { "" },
                    audit.accuracy,
                    audit.sample,
                    audit.kappa
                );
            }
            println!(
                "🧑‍🏫 {} of {} items sent passed the gate and are in {} (${:.4} spent). Rejected: {:?}",
                summary.accepted,
                summary.items_sent,
                a.output.display(),
                summary.cost_usd,
                summary.rejected_by_reason
            );
            let rec = LedgerRecord::from_teacher_label(&summary, &a.queue, a.round)?;
            record_run(&a.ledger, &rec);
        }
        TeacherCommands::Refresh(r) => {
            super::deprecated("teacher refresh", "'lemmata probe refresh'");
            handle_probe_refresh(r)?;
        }
        TeacherCommands::Round(r) => match lemmata::teacher::round::run(&r, max_len)? {
            std::ops::ControlFlow::Continue(rounds) => {
                println!(
                    "\n{}",
                    lemmata::teacher::round::flywheel_table(&rounds, r.target_accuracy)
                );
            }
            std::ops::ControlFlow::Break(checkpoints) => {
                println!(
                    "\n⏸  Tier 2 training stopped at a checkpoint in {} (Spot interruption or a signal). Run the same command again to resume it.",
                    checkpoints.display()
                );
                std::process::exit(lemmata::finetune::EXIT_INTERRUPTED);
            }
        },
    }
    Ok(())
}
