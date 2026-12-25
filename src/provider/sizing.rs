//! Which instance a job needs, and which jobs share one.

use anyhow::{Result, bail};
use serde::Serialize;

use super::{JobHardwareSpec, ModelKind, PackMode};

/// GPUs on one multi-GPU box (`g6.12xlarge`, `g6e.12xlarge`, `g5.12xlarge`).
pub const GPUS_PER_BOX: usize = 4;

/// Datasets above 100 MiB (or 200k rows / 25M tokens) need more than 16 GB host RAM and 4 vCPUs
/// for tokenization, DataLoader workers, and checkpoint staging.
const MEDIUM_DATASET_BYTES: u64 = 100 * 1024 * 1024;
const MEDIUM_DATASET_ROWS: usize = 200_000;
const MEDIUM_DATASET_TOKENS: u64 = 25_000_000;

/// Datasets above 500 MiB (e.g. ~1 GB, or 1M rows / 125M tokens) need 64 GB host RAM and faster
/// L40S throughput to avoid host OOM and multi-day runtimes on a single L4.
const LARGE_DATASET_BYTES: u64 = 500 * 1024 * 1024;
const LARGE_DATASET_ROWS: usize = 1_000_000;
const LARGE_DATASET_TOKENS: u64 = 125_000_000;

/// The sizing advice for one job.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Sizing {
    pub instance_type: &'static str,
    /// GPU memory that training takes, in GB: from, to.
    pub vram_gb: (u32, u32),
    pub note: &'static str,
    /// Clear one-line explanation of why this instance was chosen (model size + dataset size).
    pub rationale: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DataTier {
    Small,
    Medium,
    Large,
}

fn data_tier(spec: &JobHardwareSpec) -> DataTier {
    let bytes = spec.dataset_bytes.unwrap_or(0);
    let rows = spec.dataset_rows.unwrap_or(0);
    let tokens = spec.estimated_tokens.unwrap_or(0);
    if bytes >= LARGE_DATASET_BYTES || rows >= LARGE_DATASET_ROWS || tokens >= LARGE_DATASET_TOKENS
    {
        DataTier::Large
    } else if bytes >= MEDIUM_DATASET_BYTES
        || rows >= MEDIUM_DATASET_ROWS
        || tokens >= MEDIUM_DATASET_TOKENS
    {
        DataTier::Medium
    } else {
        DataTier::Small
    }
}

fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

fn format_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn data_summary(spec: &JobHardwareSpec) -> Option<String> {
    let mut parts = Vec::new();
    if let Some(b) = spec.dataset_bytes {
        parts.push(format!("{} train data", format_bytes(b)));
    }
    if let Some(r) = spec.dataset_rows {
        parts.push(format!("{} rows", format_count(r as u64)));
    }
    if let Some(t) = spec.estimated_tokens
        && t >= 1_000
    {
        parts.push(format!("~{} tokens", format_count(t)));
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

fn instance_specs(instance_type: &str) -> &'static str {
    match instance_type {
        "g6.xlarge" => "1x L4, 24 GB VRAM, 16 GB RAM",
        "g6.2xlarge" => "1x L4, 24 GB VRAM, 32 GB RAM, 8 vCPU",
        "g6.12xlarge" => "4x L4, 96 GB VRAM, 192 GB RAM",
        "g6e.xlarge" => "1x L40S, 48 GB VRAM, 32 GB RAM",
        "g6e.2xlarge" => "1x L40S, 48 GB VRAM, 64 GB RAM, 8 vCPU",
        "g6e.12xlarge" => "4x L40S, 192 GB VRAM, 192 GB RAM",
        "g5.xlarge" => "1x A10G, 24 GB VRAM, 16 GB RAM",
        "g5.2xlarge" => "1x A10G, 24 GB VRAM, 32 GB RAM, 8 vCPU",
        "g5.12xlarge" => "4x A10G, 96 GB VRAM, 192 GB RAM",
        _ => "custom GPU instance",
    }
}

fn upgrade_for_data(base: &str, tier: DataTier) -> Option<(&'static str, &'static str)> {
    match (base, tier) {
        ("g6.xlarge", DataTier::Medium) => Some((
            "g6.2xlarge",
            "needs 32 GB host RAM and 8 vCPUs for medium-large training data",
        )),
        ("g6.xlarge", DataTier::Large) => Some((
            "g6.2xlarge",
            "needs 32 GB host RAM and 8 vCPUs on L4 for large (~1 GB) training data while staying within an $8/8h budget (pass --instance-type g6e.2xlarge for faster L40S throughput)",
        )),
        ("g5.xlarge", DataTier::Medium | DataTier::Large) => Some((
            "g5.2xlarge",
            "needs 32 GB host RAM and 8 vCPUs for medium/large training data",
        )),
        ("g6e.xlarge", DataTier::Large) => Some((
            "g6e.2xlarge",
            "needs 64 GB host RAM and 8 vCPUs on L40S for large (~1 GB) training data",
        )),
        _ => None,
    }
}

/// The instance type for a job of this size, factoring in both base model memory and training
/// dataset size.
pub fn advise(spec: &JobHardwareSpec) -> Result<Sizing> {
    let Some(b) = spec.params_billion else {
        bail!("The size of the base model is not known. Name an instance type.");
    };
    if !b.is_finite() || b <= 0.0 {
        bail!("A base model of {b} billion parameters is not possible.");
    }
    let (base_type, vram_gb, base_note) = match (spec.kind, spec.qlora) {
        (ModelKind::FrozenHead, _) => (
            "g6.xlarge",
            (2, 12),
            "One L4. The head also trains on a laptop once the embeddings are cached.",
        ),
        (ModelKind::Encoder, _) if b <= 0.6 => (
            "g6.xlarge",
            (4, 14),
            "One L4 with 24 GB. Four such jobs fit one g6.12xlarge.",
        ),
        _ if b <= 1.0 => ("g6.xlarge", (10, 20), "One L4 with 24 GB, LoRA."),
        _ if b <= 2.0 => (
            "g6.2xlarge",
            (10, 20),
            "One L4 with 24 GB, LoRA, and 32 GB of host memory to load the base.",
        ),
        // A model that calls itself 9B can have 9.4 billion parameters.
        (_, true) if b <= 10.0 => ("g6.2xlarge", (14, 22), "One L4 with 24 GB, QLoRA."),
        _ if b <= 10.0 => ("g6e.xlarge", (22, 42), "One L40S with 48 GB, LoRA."),
        (_, true) if b <= 32.0 => (
            "g6e.12xlarge",
            (28, 48),
            "Four L40S. QLoRA alone also fits one L40S (g6e.xlarge).",
        ),
        _ if b <= 32.0 => (
            "g6e.12xlarge",
            (75, 120),
            "Four L40S with 192 GB in total, FSDP. A p4d or p5 instance also works.",
        ),
        _ => bail!(
            "There is no sizing advice for {b} billion parameters. Name an instance type, such as p5.48xlarge."
        ),
    };
    let tier = data_tier(spec);
    let kind_label = match spec.kind {
        ModelKind::Encoder => "encoder",
        ModelKind::Decision => "decision model",
        ModelKind::FrozenHead => "frozen-head model",
    };
    let data = data_summary(spec);
    let (instance_type, note, rationale) = if let Some((upgraded, why)) =
        upgrade_for_data(base_type, tier)
    {
        let data_desc = data.as_deref().unwrap_or("large dataset");
        let rationale = format!(
            "{upgraded} ({}): {b:.2}B {kind_label} with {data_desc} upgraded from {base_type} ({why}).",
            instance_specs(upgraded)
        );
        (upgraded, why, rationale)
    } else {
        let data_clause = data
            .as_deref()
            .map(|d| format!(" with {d}"))
            .unwrap_or_default();
        let rationale = format!(
            "{base_type} ({}): {b:.2}B {kind_label}{data_clause} fits cleanly ({base_note})",
            instance_specs(base_type)
        );
        (base_type, base_note, rationale)
    };
    Ok(Sizing {
        instance_type,
        vram_gb,
        note,
        rationale,
    })
}

/// Chooses the instance type for `spec` (falling back to `default_instance_type` when model size
/// is unknown) and returns `(instance_type, one_line_rationale)`.
pub fn explain_choice(
    spec: &JobHardwareSpec,
    default_instance_type: &str,
) -> Result<(String, String)> {
    if let Some(explicit) = &spec.instance_type {
        let data_clause = data_summary(spec)
            .map(|d| format!(" ({d})"))
            .unwrap_or_default();
        return Ok((
            explicit.clone(),
            format!("{explicit}: selected by --instance-type{data_clause}."),
        ));
    }
    if spec.params_billion.is_some() {
        let sizing = advise(spec)?;
        return Ok((sizing.instance_type.to_string(), sizing.rationale));
    }
    let tier = data_tier(spec);
    let data = data_summary(spec);
    if let Some((upgraded, why)) = upgrade_for_data(default_instance_type, tier) {
        let data_desc = data.as_deref().unwrap_or("large dataset");
        Ok((
            upgraded.to_string(),
            format!(
                "{upgraded} ({}): upgraded from default {default_instance_type} for {data_desc} ({why}).",
                instance_specs(upgraded)
            ),
        ))
    } else {
        let data_clause = data
            .as_deref()
            .map(|d| format!(" for {d}"))
            .unwrap_or_default();
        Ok((
            default_instance_type.to_string(),
            format!(
                "{default_instance_type} ({}): default instance type{data_clause}.",
                instance_specs(default_instance_type)
            ),
        ))
    }
}

/// The four-GPU instance whose GPUs equal the one GPU of `instance_type`.
pub(super) fn box_for(instance_type: &str) -> Option<&'static str> {
    let (family, size) = instance_type.split_once('.')?;
    if !matches!(size, "xlarge" | "2xlarge" | "4xlarge" | "8xlarge") {
        return None;
    }
    match family {
        "g6" => Some("g6.12xlarge"),
        "g6e" => Some("g6e.12xlarge"),
        "g5" => Some("g5.12xlarge"),
        _ => None,
    }
}

/// Groups jobs (by index) that share one instance. `types` holds the single-job instance type of
/// each job. Packing a returned group again returns the same group.
pub fn pack_jobs(
    jobs: &[&JobHardwareSpec],
    types: &[String],
    mode: PackMode,
) -> Result<Vec<Vec<usize>>> {
    if jobs.len() != types.len() {
        bail!("{} jobs but {} instance types", jobs.len(), types.len());
    }
    let alone = || (0..jobs.len()).map(|i| vec![i]).collect::<Vec<_>>();
    if mode == PackMode::PerJob || (mode == PackMode::Auto && !similar(jobs, types)) {
        return Ok(alone());
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (i, t) in types.iter().enumerate() {
        let room = groups.iter_mut().find(|g| {
            g.len() < GPUS_PER_BOX && box_for(t).is_some() && box_for(&types[g[0]]) == box_for(t)
        });
        match room {
            Some(g) => g.push(i),
            None => groups.push(vec![i]),
        }
    }
    // A remainder of one or two jobs is cheaper on small instances.
    if mode == PackMode::Auto {
        groups = groups
            .into_iter()
            .flat_map(|g| match g.len() {
                0..3 => g.into_iter().map(|i| vec![i]).collect(),
                _ => vec![g],
            })
            .collect();
    }
    Ok(groups)
}

/// Three or more jobs on the same kind of GPU, of at most 2 billion parameters, whose expected
/// times differ by at most half.
fn similar(jobs: &[&JobHardwareSpec], types: &[String]) -> bool {
    let small = |s: &JobHardwareSpec| s.params_billion.is_some_and(|b| b <= 2.0);
    let same = |s: &JobHardwareSpec| s.kind == jobs[0].kind && s.qlora == jobs[0].qlora;
    if jobs.len() < 3
        || !jobs.iter().all(|s| small(s) && same(s))
        || !types.iter().all(|t| *t == types[0])
        || box_for(&types[0]).is_none()
    {
        return false;
    }
    let minutes: Vec<f64> = jobs.iter().filter_map(|s| s.expected_minutes).collect();
    let (min, max) = minutes
        .iter()
        .fold((f64::MAX, 0.0f64), |(lo, hi), m| (lo.min(*m), hi.max(*m)));
    minutes.is_empty() || (minutes.len() == jobs.len() && max <= 1.5 * min)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(kind: ModelKind, b: f64, qlora: bool, minutes: Option<f64>) -> JobHardwareSpec {
        JobHardwareSpec {
            kind,
            params_billion: Some(b),
            qlora,
            expected_minutes: minutes,
            instance_type: None,
            dataset_bytes: None,
            dataset_rows: None,
            estimated_tokens: None,
        }
    }

    #[test]
    fn dataset_size_upgrades_instance_and_explains_why() {
        let small = JobHardwareSpec {
            dataset_bytes: Some(2 * 1024 * 1024),
            dataset_rows: Some(4_000),
            estimated_tokens: Some(500_000),
            ..spec(ModelKind::Encoder, 0.3, false, None)
        };
        let got_small = advise(&small).unwrap();
        assert_eq!(got_small.instance_type, "g6.xlarge");
        assert!(
            got_small.rationale.contains("g6.xlarge") && got_small.rationale.contains("2.0 MB"),
            "{}",
            got_small.rationale
        );

        let medium = JobHardwareSpec {
            dataset_bytes: Some(200 * 1024 * 1024),
            dataset_rows: Some(400_000),
            estimated_tokens: Some(50_000_000),
            ..spec(ModelKind::Encoder, 0.3, false, None)
        };
        let got_medium = advise(&medium).unwrap();
        assert_eq!(got_medium.instance_type, "g6.2xlarge");
        assert!(
            got_medium.rationale.contains("upgraded from g6.xlarge")
                && got_medium.rationale.contains("32 GB"),
            "{}",
            got_medium.rationale
        );

        let one_gb = JobHardwareSpec {
            dataset_bytes: Some(1_024 * 1024 * 1024),
            dataset_rows: Some(2_200_000),
            estimated_tokens: Some(250_000_000),
            ..spec(ModelKind::Encoder, 0.3, false, None)
        };
        let got_large = advise(&one_gb).unwrap();
        assert_eq!(got_large.instance_type, "g6.2xlarge");
        assert!(
            got_large.rationale.contains("upgraded from g6.xlarge")
                && got_large.rationale.contains("32 GB")
                && got_large.rationale.contains("1.00 GB"),
            "{}",
            got_large.rationale
        );
        // 8h worst-case on g6.2xlarge ($0.9776/h + EBS/IPv4 + 2m boot) fits within an $8 budget.
        let eight_hour_worst = crate::provider::worst_case_usd(0.9776, 8 * 3600);
        assert!(
            eight_hour_worst <= 8.0,
            "g6.2xlarge 8h worst-case (${eight_hour_worst:.4}) must fit $8 budget"
        );

        // Larger models already on L40S (g6e.xlarge) upgrade to g6e.2xlarge (64 GB RAM) at 1 GB.
        let big_model_one_gb = JobHardwareSpec {
            dataset_bytes: Some(1_024 * 1024 * 1024),
            ..spec(ModelKind::Decision, 7.0, false, None)
        };
        assert_eq!(
            advise(&big_model_one_gb).unwrap().instance_type,
            "g6e.2xlarge"
        );

        // Monotonic default upgrades on g5.xlarge: Small -> g5.xlarge, Medium/Large -> g5.2xlarge.
        let no_params = |bytes| JobHardwareSpec {
            params_billion: None,
            dataset_bytes: bytes,
            ..spec(ModelKind::Encoder, 0.3, false, None)
        };
        assert_eq!(
            explain_choice(&no_params(Some(1024)), "g5.xlarge")
                .unwrap()
                .0,
            "g5.xlarge"
        );
        assert_eq!(
            explain_choice(&no_params(Some(200 * 1024 * 1024)), "g5.xlarge")
                .unwrap()
                .0,
            "g5.2xlarge"
        );
        assert_eq!(
            explain_choice(&no_params(Some(1_024 * 1024 * 1024)), "g5.xlarge")
                .unwrap()
                .0,
            "g5.2xlarge"
        );

        // Explicit --instance-type always wins and says why.
        let explicit = JobHardwareSpec {
            instance_type: Some("g5.xlarge".into()),
            ..one_gb
        };
        let (chosen, why) = explain_choice(&explicit, "g6.xlarge").unwrap();
        assert_eq!(chosen, "g5.xlarge");
        assert!(why.contains("--instance-type"), "{why}");
    }

    #[test]
    fn the_advice_follows_the_memory_that_training_takes() {
        use ModelKind::*;
        for (kind, b, qlora, want) in [
            (Encoder, 0.1, false, "g6.xlarge"),
            (Encoder, 0.6, false, "g6.xlarge"),
            (Decision, 0.8, false, "g6.xlarge"),
            (Decision, 2.0, false, "g6.2xlarge"),
            (FrozenHead, 4.0, false, "g6.xlarge"),
            (Decision, 4.0, false, "g6e.xlarge"),
            (Decision, 9.0, true, "g6.2xlarge"),
            (Decision, 9.41, false, "g6e.xlarge"),
            (Decision, 27.0, false, "g6e.12xlarge"),
        ] {
            let got = advise(&spec(kind, b, qlora, None)).unwrap();
            assert_eq!(got.instance_type, want, "{kind:?} {b}B qlora={qlora}");
        }
        assert!(advise(&spec(Decision, 70.0, false, None)).is_err());
        assert!(advise(&spec(Decision, f64::NAN, false, None)).is_err());
        assert!(
            advise(&JobHardwareSpec {
                params_billion: None,
                ..spec(Encoder, 1.0, false, None)
            })
            .is_err()
        );
    }

    #[test]
    fn auto_packs_three_similar_small_jobs_and_nothing_else() {
        let pack = |specs: &[JobHardwareSpec], mode| {
            let types: Vec<String> = specs
                .iter()
                .map(|s| advise(s).unwrap().instance_type.to_string())
                .collect();
            pack_jobs(&specs.iter().collect::<Vec<_>>(), &types, mode).unwrap()
        };
        let enc = |m| spec(ModelKind::Encoder, 0.3, false, m);
        let auto = PackMode::Auto;
        assert_eq!(pack(&[enc(None), enc(None)], auto), [[0], [1]]);
        assert_eq!(pack(&vec![enc(None); 3], auto), [[0, 1, 2]]);
        // Six jobs: one full box, and a remainder of two on small instances.
        assert_eq!(
            pack(&vec![enc(None); 6], auto),
            [vec![0, 1, 2, 3], vec![4], vec![5]]
        );
        // Different lengths, or one unknown length: the box would wait for the longest job.
        let mixed = [enc(Some(10.0)), enc(Some(12.0)), enc(Some(60.0))];
        assert_eq!(pack(&mixed, auto).len(), 3);
        assert_eq!(
            pack(&[enc(Some(10.0)), enc(None), enc(None)], auto).len(),
            3
        );
        let big = spec(ModelKind::Decision, 8.0, false, None);
        assert_eq!(pack(&vec![big.clone(); 4], auto).len(), 4);

        assert_eq!(pack(&vec![enc(None); 3], PackMode::PerJob).len(), 3);
        // Asked for, packing also takes two jobs, but never two kinds of GPU in one box.
        let two_kinds = [enc(None), big.clone(), enc(None), big];
        assert_eq!(pack(&two_kinds, PackMode::MultiGpu), [[0, 2], [1, 3]]);
        // A job that fills four GPUs stays alone.
        let huge = spec(ModelKind::Decision, 27.0, false, None);
        assert_eq!(pack(&vec![huge; 2], PackMode::MultiGpu), [[0], [1]]);
    }
}
