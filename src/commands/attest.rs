//! `lemmata attest`.

use anyhow::{Result, bail};

use lemmata::cli::{AttestArgs, AttestCommands};
use lemmata::engine::AttestationEngine;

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
                    "🔍 Verifying cryptographic decision receipts in: {}",
                    verify_args.receipt_log.display()
                ),
            );
            let report = AttestationEngine::verify_ledger(&receipts, &verify_args.secret_key);

            if verify_args.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "\n🛡️  Attestation Verification Report:\n   Total Receipts Evaluated : {}\n   Valid Cryptographic Sigs : {}\n   Invalid / Tampered Sigs  : {}\n   Hash Chain Intact        : {}",
                    report.total_receipts,
                    report.valid_receipts,
                    report.invalid_receipts,
                    if report.chain_intact {
                        "✅ YES"
                    } else {
                        "❌ NO (Chain Broken!)"
                    }
                );
                if let Some(idx) = report.broken_link_index {
                    println!("   ⚠️  First broken chain link at receipt #{}", idx);
                }
                for reason in &report.failure_reasons {
                    println!("   ❌ {}", reason);
                }
            }

            if !report.chain_intact || report.invalid_receipts > 0 {
                bail!("Attestation verification failed: Audit trail is tampered or invalid!");
            }
            if !verify_args.json {
                println!(
                    "\n✅ All receipt digests, HMAC-SHA256 signatures, and hash chain links verified."
                );
            }
        }
    }
    Ok(())
}
