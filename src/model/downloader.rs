use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use super::checkpoint::Checkpoint;

/// How lemmata runs the Hugging Face CLI: `hf`, else `huggingface-cli`, else
/// `uvx --from huggingface_hub hf`, which needs no global install.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfCli {
    /// The program, then the arguments that come before the subcommand.
    pub argv: Vec<String>,
}

impl HfCli {
    /// The first Hugging Face CLI that runs from `PATH`.
    pub fn detect() -> Result<Self> {
        Self::detect_with(|probe| {
            Command::new(probe[0])
                .args(&probe[1..])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
        })
    }

    /// `detect`, with `runs` saying whether a probe command succeeds.
    pub fn detect_with(runs: impl Fn(&[&str]) -> bool) -> Result<Self> {
        // uvx fetches huggingface_hub on first use, so the probe only checks that uvx runs.
        let candidates: [(&[&str], &[&str]); 3] = [
            (&["hf", "--help"], &["hf"]),
            (&["huggingface-cli", "--help"], &["huggingface-cli"]),
            (
                &["uvx", "--version"],
                &["uvx", "--from", "huggingface_hub", "hf"],
            ),
        ];
        match candidates.into_iter().find(|(probe, _)| runs(probe)) {
            Some((_, argv)) => Ok(Self {
                argv: argv.iter().map(|a| a.to_string()).collect(),
            }),
            None => bail!(
                "No Hugging Face CLI found: neither `hf`, `huggingface-cli`, nor `uvx` is in PATH.\n\
                 Install uv (lemmata then runs `uvx --from huggingface_hub hf`):\n\
                   curl -LsSf https://astral.sh/uv/install.sh | sh\n\
                 or the CLI itself:\n\
                   pip install -U huggingface_hub"
            ),
        }
    }

    /// A CLI that is assumed to be installed, such as `hf`.
    pub fn named(bin: &str) -> Self {
        Self {
            argv: vec![bin.to_string()],
        }
    }

    /// A `Command` that runs the CLI, ready for a subcommand.
    pub fn command(&self) -> Command {
        let mut cmd = Command::new(&self.argv[0]);
        cmd.args(&self.argv[1..]);
        cmd
    }
}

impl std::fmt::Display for HfCli {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.argv.join(" "))
    }
}

pub struct Downloader {
    pub cli: HfCli,
}

impl Downloader {
    /// Use the first Hugging Face CLI that runs (see [`HfCli::detect`]).
    pub fn detect() -> Result<Self> {
        Ok(Self {
            cli: HfCli::detect()?,
        })
    }

    /// Check if the user is authenticated in Hugging Face CLI.
    pub fn check_auth(&self) -> Option<String> {
        let output = self.cli.command().args(["auth", "whoami"]).output().ok()?;

        if output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
            Some(stdout)
        } else {
            None
        }
    }

    /// Download a System 1 checkpoint to a local directory.
    pub fn download(&self, checkpoint: Checkpoint, target_dir: &Path, dry_run: bool) -> Result<()> {
        if checkpoint == Checkpoint::AutoRoute {
            println!(
                "⚡ `route` dispatches across English + Multilingual Laya checkpoints; downloading both..."
            );
            let en_dir = if target_dir == Path::new("models/laya") {
                Checkpoint::English.local_dir()
            } else {
                target_dir.to_path_buf()
            };
            let multi_dir = if target_dir == Path::new("models/laya") {
                Checkpoint::Multilingual.local_dir()
            } else {
                target_dir.join("multilingual")
            };
            self.download(Checkpoint::English, &en_dir, dry_run)?;
            return self.download(Checkpoint::Multilingual, &multi_dir, dry_run);
        }

        let effective_dir = if target_dir == Path::new("models/laya") {
            checkpoint.local_dir()
        } else {
            target_dir.to_path_buf()
        };
        let repo_id = checkpoint.repo_id();
        let target_str = effective_dir.display().to_string();

        println!("⚡ System 1 Checkpoint: {}", repo_id);
        println!("   Backbone:        {}", checkpoint.backbone());
        println!("   Parameters:      {}", checkpoint.param_count());
        println!("   Context Window:  {} tokens", checkpoint.context_window());
        println!("   Destination:     {}", target_str);

        if let Some(user_info) = self.check_auth() {
            println!("   HF Auth:         Logged in ({})", user_info);
        } else {
            println!("   HF Auth:         No active token found (public download)");
        }

        if dry_run {
            println!("\n[DRY RUN] Would execute command:");
            println!(
                "   {} download {} --local-dir {} --exclude \"onnx/*\" --exclude \"*.bin\"",
                self.cli, repo_id, target_str
            );
            return Ok(());
        }

        std::fs::create_dir_all(&effective_dir)
            .with_context(|| format!("Failed to create directory: {}", target_str))?;

        println!("\n📥 Downloading model files via {}...", self.cli);
        let mut cmd = self.cli.command();
        cmd.args([
            "download",
            repo_id,
            "--local-dir",
            &target_str,
            "--exclude",
            "onnx/*",
            "--exclude",
            "*.bin",
            "--exclude",
            "img/*",
            "--exclude",
            "*.jpeg",
        ]);

        let status = cmd
            .status()
            .with_context(|| format!("Failed to execute {} download", self.cli))?;

        if !status.success() {
            bail!(
                "Download failed with exit code {:?}. Verify network connection and permissions.",
                status.code()
            );
        }

        let report = self.verify_checkpoint(checkpoint, &effective_dir)?;
        if !report.is_valid {
            bail!(
                "Verification failed after download in {}; missing required files: {:?}",
                report.path.display(),
                report.missing
            );
        }
        println!(
            "✅ Download and verification complete: {}",
            report.path.display()
        );
        Ok(())
    }

    /// Verify that essential model files are present for a specific checkpoint under `target_dir`.
    pub fn verify_checkpoint(
        &self,
        checkpoint: Checkpoint,
        target_dir: &Path,
    ) -> Result<VerificationReport> {
        if checkpoint == Checkpoint::AutoRoute {
            let en_dir = if target_dir == Path::new("models/laya") {
                Checkpoint::English.local_dir()
            } else {
                target_dir.to_path_buf()
            };
            let multi_dir = if target_dir == Path::new("models/laya") {
                Checkpoint::Multilingual.local_dir()
            } else {
                target_dir.join("multilingual")
            };
            let mut en_rep = self.verify(&en_dir)?;
            let multi_rep = self.verify(&multi_dir)?;
            for (f, sz) in multi_rep.found {
                en_rep.found.push((format!("multilingual/{f}"), sz));
            }
            for m in multi_rep.missing {
                en_rep.missing.push(format!("multilingual/{m}"));
            }
            en_rep.is_valid = en_rep.missing.is_empty();
            return Ok(en_rep);
        }
        if target_dir == Path::new("models/laya") {
            let ckpt_dir = checkpoint.local_dir();
            return self.verify(&ckpt_dir);
        }
        let sub = checkpoint.local_subdir();
        if !sub.is_empty() && !target_dir.ends_with(sub) {
            let candidate = target_dir.join(sub);
            if candidate.exists() {
                return self.verify(&candidate);
            }
        }
        self.verify(target_dir)
    }

    /// Verify that essential model files (Laya or standard Hugging Face Safetensors layout) are present.
    pub fn verify(&self, target_dir: &Path) -> Result<VerificationReport> {
        let resolved_dir = if target_dir.exists()
            && !target_dir.join("rl_agent_config.json").exists()
            && !target_dir.join("config.json").exists()
        {
            ["multilingual", "typed-decisions"]
                .iter()
                .map(|sub| target_dir.join(sub))
                .find(|p| p.join("rl_agent_config.json").exists() || p.join("config.json").exists())
                .unwrap_or_else(|| target_dir.to_path_buf())
        } else {
            target_dir.to_path_buf()
        };

        let is_laya_layout = resolved_dir.join("rl_agent_config.json").exists()
            || resolved_dir.join("encoder/config.json").exists();

        let required_files: &[&str] = if is_laya_layout {
            &[
                "rl_agent_config.json",
                "model.safetensors",
                "tokenizer/tokenizer.json",
                "encoder/config.json",
            ]
        } else {
            &["config.json", "model.safetensors", "tokenizer.json"]
        };

        let mut found = Vec::new();
        let mut missing = Vec::new();

        for &rel in required_files {
            let p = resolved_dir.join(rel);
            if p.exists() {
                let size = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                found.push((rel.to_string(), size));
            } else {
                missing.push(rel.to_string());
            }
        }

        let is_valid = missing.is_empty();
        Ok(VerificationReport {
            path: resolved_dir,
            is_valid,
            found,
            missing,
        })
    }
}

pub struct VerificationReport {
    pub path: PathBuf,
    pub is_valid: bool,
    pub found: Vec<(String, u64)>,
    pub missing: Vec<String>,
}

#[cfg(test)]
mod hf_cli_tests {
    use super::HfCli;

    fn found(installed: &[&str]) -> anyhow::Result<HfCli> {
        HfCli::detect_with(|probe| installed.contains(&probe[0]))
    }

    #[test]
    fn hf_cli_prefers_hf_then_huggingface_cli_then_uvx() {
        let argv = |cli: HfCli| cli.argv;
        assert_eq!(
            argv(found(&["hf", "huggingface-cli", "uvx"]).unwrap()),
            ["hf"]
        );
        assert_eq!(
            argv(found(&["huggingface-cli", "uvx"]).unwrap()),
            ["huggingface-cli"]
        );
        let uvx = found(&["uvx"]).unwrap();
        assert_eq!(uvx.argv, ["uvx", "--from", "huggingface_hub", "hf"]);
        assert_eq!(uvx.to_string(), "uvx --from huggingface_hub hf");
        let cmd = uvx.command();
        assert_eq!(cmd.get_program(), "uvx");
        assert_eq!(cmd.get_args().count(), 3);
        let err = found(&[]).unwrap_err().to_string();
        assert!(err.contains("astral.sh/uv/install.sh"), "{err}");
    }
}
