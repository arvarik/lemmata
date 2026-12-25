//! `lemmata teacher`.

use std::path::Path;

use anyhow::Result;

use lemmata::engine::ledger::{LedgerRecord, record_run};
use lemmata::ui::term::{self, Report, Verdict};

use super::probe::handle_probe_refresh;
use super::provider::{AwsTrainOutcome, train_on_aws};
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
            let schema_path = a.schema.clone();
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
                    diverse: !a.no_diverse,
                    max_similarity: a.max_similarity,
                    exclude: a.exclude,
                    output: a.output,
                })?;
            let deferred_note = if summary.diversity_deferred > 0 {
                format!(", {} deferred for diversity", summary.diversity_deferred)
            } else {
                String::new()
            };
            Report::status(
                Verdict::Pass,
                format!(
                    "Queued {} of {} pool items -> {}.",
                    term::fmt_count(summary.queued as u64),
                    term::fmt_count(summary.pool_rows as u64),
                    summary.output.display()
                ),
            )
            .note(format!(
                "{} already in a split, {} near-duplicates{deferred_note}. Flagged: {:?}.",
                summary.excluded.values().sum::<usize>(),
                summary.near_duplicates,
                summary.flagged
            ))
            .next_cmd(format!(
                "lemmata teacher label --queue {} --schema {} --teacher openai:gpt-4o-mini --output labeled.jsonl",
                term::shell_path(&summary.output),
                term::shell_path(&schema_path)
            ))
            .print()?;
        }
        TeacherCommands::Label(a) => {
            use lemmata::teacher::label::{LabelOptions, run};
            let inputs = [
                ("--queue", Some(&*a.queue)),
                ("--schema", Some(&*a.schema)),
                ("--audit-val", a.audit_val.as_deref()),
            ];
            keep_inputs(&[("--output", Some(&*a.output))], &inputs)?;
            let schema_path = a.schema.clone();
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
            let mut rep = Report::status(
                Verdict::Pass,
                format!(
                    "Labelled {} of {} items -> {} ({} spent).",
                    term::fmt_count(summary.accepted as u64),
                    term::fmt_count(summary.items_sent as u64),
                    a.output.display(),
                    term::fmt_cost_usd(summary.cost_usd)
                ),
            );
            if let Some(audit) = &summary.audit {
                rep = rep.note(format!(
                    "Val audit{}: accuracy {} on {} rows, kappa {:?}.",
                    if audit.cached { " (cached)" } else { "" },
                    term::fmt_score(audit.accuracy),
                    audit.sample,
                    audit.kappa
                ));
            }
            if !summary.rejected_by_reason.is_empty() {
                rep = rep.note(format!("Rejected: {:?}.", summary.rejected_by_reason));
            }
            rep.next_cmd(format!(
                "lemmata dataset doctor --file {} --schema {} --fix --out clean_labeled.jsonl",
                term::shell_path(&a.output),
                term::shell_path(&schema_path)
            ))
            .print()?;
            let rec = LedgerRecord::from_teacher_label(&summary, &a.queue, a.round)?;
            record_run(&a.ledger, &rec);
        }
        TeacherCommands::Refresh(r) => {
            super::deprecated("teacher refresh", "'lemmata probe refresh'");
            handle_probe_refresh(r)?;
        }
        TeacherCommands::Round(r) => {
            let outcome = lemmata::teacher::round::run_with_trainer(
                &r,
                max_len,
                &|ft, max_len| match ft.remote.on.provider {
                    Some(lemmata::cli::ProviderName::Aws) => match train_on_aws(ft, max_len)? {
                        AwsTrainOutcome::Finished(outcome, usd) => Ok((outcome, Some(usd))),
                        AwsTrainOutcome::Detached => anyhow::bail!(
                            "--detach cannot be used with `teacher round`: each round must wait for training to finish so it can verify artifacts, evaluate on gold val, and gate promotion."
                        ),
                    },
                    None => Ok((lemmata::finetune::run_from_args(ft, max_len)?, None)),
                },
            )?;
            match outcome {
                std::ops::ControlFlow::Continue(rounds) => {
                    println!(
                        "\n{}",
                        lemmata::teacher::round::flywheel_table(&rounds, r.target_accuracy)
                    );
                }
                std::ops::ControlFlow::Break(checkpoints) => {
                    let _ = Report::status(
                        Verdict::Warn,
                        format!(
                            "Tier 2 training stopped at a checkpoint in {} (Spot interruption or signal). Run the same command again to resume.",
                            checkpoints.display()
                        ),
                    )
                    .print();
                    std::process::exit(lemmata::finetune::EXIT_INTERRUPTED);
                }
            }
        }
    }
    Ok(())
}
