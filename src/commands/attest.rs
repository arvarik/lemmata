//! `lemmata attest`.

use anyhow::{Result, bail};

use lemmata::cli::{AttestArgs, AttestCommands};
use lemmata::engine::AttestationEngine;
use lemmata::ui::term::{self, Cell, Column, Report, Table, Verdict};

use super::log_status;

pub fn handle_attest(args: AttestArgs) -> Result<()> {
    match args.action {
        AttestCommands::Verify(verify_args) => {
            let reader = std::io::BufReader::new(std::fs::File::open(&verify_args.receipt_log)?);
            let mut receipts: Vec<lemmata::engine::DecisionReceipt> = Vec::new();
            for line in std::io::BufRead::lines(reader) {
                let l = line?;
                if !l.trim().is_empty() {
                    receipts.push(serde_json::from_str(&l)?);
                }
            }

            log_status(
                verify_args.json,
                format!(
                    "Verifying cryptographic decision receipts in: {}",
                    verify_args.receipt_log.display()
                ),
            );
            let report = AttestationEngine::verify_ledger(&receipts, &verify_args.secret_key);
            let ok = report.chain_intact && report.invalid_receipts == 0;

            if verify_args.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                let mut table = Table::new([Column::left("Check"), Column::right("Result")]);
                table
                    .row([
                        Cell::text("Total receipts"),
                        Cell::text(term::fmt_count(report.total_receipts as u64)),
                    ])
                    .row([
                        Cell::text("Valid signatures"),
                        Cell::text(term::fmt_count(report.valid_receipts as u64)),
                    ])
                    .row([
                        Cell::text("Invalid / tampered"),
                        if report.invalid_receipts > 0 {
                            Cell::fail(term::fmt_count(report.invalid_receipts as u64))
                        } else {
                            Cell::text("0")
                        },
                    ])
                    .row([
                        Cell::text("Hash chain intact"),
                        if report.chain_intact {
                            Cell::status(Verdict::Pass, "yes")
                        } else {
                            Cell::status(Verdict::Fail, "broken")
                        },
                    ]);

                let (verdict, tag, headline) = if ok {
                    (
                        Verdict::Pass,
                        "VERIFIED",
                        format!(
                            "All {} receipts, HMAC-SHA256 signatures, and hash links verified.",
                            term::fmt_count(report.total_receipts as u64)
                        ),
                    )
                } else {
                    (
                        Verdict::Fail,
                        "FAILED",
                        format!(
                            "Audit trail verification failed ({} invalid, chain {}).",
                            report.invalid_receipts,
                            if report.chain_intact {
                                "intact"
                            } else {
                                "broken"
                            }
                        ),
                    )
                };

                let mut rep = Report::verdict(verdict, tag, headline)
                    .table(table)
                    .note(format!(
                        "Receipt log: {}.",
                        verify_args.receipt_log.display()
                    ));
                if let Some(idx) = report.broken_link_index {
                    rep = rep.warning(format!("First broken chain link at receipt #{idx}."));
                }
                for reason in &report.failure_reasons {
                    rep = rep.note(format!("{} {reason}", term::FAIL));
                }
                rep.print()?;
            }

            if !ok {
                bail!("Attestation verification failed: Audit trail is tampered or invalid!");
            }
        }
    }
    Ok(())
}
