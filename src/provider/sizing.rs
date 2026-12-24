//! Which instance a job needs, and which jobs share one.

use anyhow::{Result, bail};
use serde::Serialize;

use super::{JobHardwareSpec, ModelKind, PackMode};

/// GPUs on one multi-GPU box (`g6.12xlarge`, `g6e.12xlarge`, `g5.12xlarge`).
pub const GPUS_PER_BOX: usize = 4;

/// The sizing advice for one job.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Sizing {
    pub instance_type: &'static str,
    /// GPU memory that training takes, in GB: from, to.
    pub vram_gb: (u32, u32),
    pub note: &'static str,
}

/// The instance type for a job of this size, from the memory that its training takes.
pub fn advise(spec: &JobHardwareSpec) -> Result<Sizing> {
    let Some(b) = spec.params_billion else {
        bail!("The size of the base model is not known. Name an instance type.");
    };
    if !b.is_finite() || b <= 0.0 {
        bail!("A base model of {b} billion parameters is not possible.");
    }
    let (instance_type, vram_gb, note) = match (spec.kind, spec.qlora) {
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
    Ok(Sizing {
        instance_type,
        vram_gb,
        note,
    })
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
        }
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
