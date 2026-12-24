//! v0.1.6 regressions: `train.py`.

use std::process::Command;

const TRAIN_PY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/finetune/templates/train.py"
);

/// The standard output of a command that must succeed.
fn stdout_of(mut cmd: Command) -> String {
    let out = cmd.output().unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).trim().to_string();
    assert!(
        out.status.success(),
        "{}\n{}",
        text(&out.stdout),
        text(&out.stderr)
    );
    text(&out.stdout)
}

/// `uv` with `args`, or `None` when it cannot run `train.py` from its cache: no test downloads
/// PyTorch.
fn uv(args: &[&str]) -> Option<Command> {
    let ready = Command::new("uv")
        .args(["run", "--offline", "--script", TRAIN_PY, "--help"])
        .output()
        .is_ok_and(|o| o.status.success());
    if !ready {
        eprintln!("skipped: uv is absent, or has no cached packages for train.py");
        return None;
    }
    let mut cmd = Command::new("uv");
    cmd.args(args);
    Some(cmd)
}

fn self_test(flag: &str) -> Option<String> {
    uv(&["run", "--offline", "--script", TRAIN_PY, flag]).map(stdout_of)
}

#[test]
fn a_resumed_run_equals_a_whole_one_and_another_runs_checkpoint_is_refused() {
    if let Some(stdout) = self_test("--self-test-resume") {
        assert!(stdout.contains("Resume self-test OK"), "{stdout}");
    }
}

#[test]
fn a_reused_directory_keeps_no_earlier_runs_files() {
    if let Some(stdout) = self_test("--self-test-stale-cleanup") {
        assert!(stdout.contains("Stale-artifact self-test OK"), "{stdout}");
    }
}

#[test]
fn training_weighs_every_batch_and_drops_no_question() {
    if let Some(stdout) = self_test("--self-test-batches") {
        assert!(stdout.contains("Batch self-test OK"), "{stdout}");
    }
}

#[test]
fn train_py_scores_answers_and_builds_mlm_prompts_as_inference_does() {
    let code = r#"
import math, runpy, sys

t = runpy.run_path(sys.argv[1])
metrics, prompt = t["validation_metrics"], t["mlm_prompt"]

def example(qid, target, kind="index", bucket="choice:2"):
    return {"qid": qid, "target": target, "target_kind": kind, "bucket": bucket}

# Question a answers option 0, three times right. Question b answers option 1, right once in two.
first, second = [2.0, 0.0], [0.0, 2.0]
rows = [(first, example("a", 0))] * 3 + [(second, example("b", 0)), (second, example("b", 1))]
m, _ = metrics(rows)
# a has F1 1. b has F1 0 and 2/3. Options of two questions are never one class.
assert m["macro_f1"] == round((1 + (0 + 2 / 3) / 2) / 2, 6), m
assert m["accuracy"] == 0.8, m
nll = lambda margin: math.log(1 + math.exp(-margin))
assert m["true_nll"] == round((4 * nll(2) + nll(-2)) / 5, 6), m
assert "micro_f1" not in m, m
# A score is the level nearest to its mean, 1 here, and not the most probable one.
m, _ = metrics([([2.0, 1.9, 2.0], example("risk", 1, bucket="score:3-5"))])
assert m["accuracy"] == 1, m

# Multi-label: from probability 0.40 (a logit of -0.405) on, and at least one option.
rows = [
    ([2.0, -1.0, -3.0], [1.0, 0.0, 0.0]),
    ([-0.3, -2.0, 1.0], [1.0, 0.0, 1.0]),
    ([-2.0, -1.0, -3.0], [0.0, 0.0, 1.0]),
]
rows = [(z, example("tags", y, "multi_label", "choice:3-5")) for z, y in rows]
m, buckets = metrics(rows)
assert m["exact_match"] == m["accuracy"] == round(2 / 3, 6), m
assert m["micro_f1"] == 0.75, m  # 3 right, 1 too many, 1 missing
assert m["macro_f1"] == round((1 + 2 / 3) / 2, 6), m
# Its temperature is fitted on the loss of sigmoid(z / T), one sample per label.
_, buckets = metrics(rows * 10)
def loss(temp):
    signs = [(z if y else -z) / temp for zs, ex in rows for z, y in zip(zs, ex["target"])]
    return sum(math.log(1 + math.exp(-s)) for s in signs) / len(signs)
for temp in (0.5, 1.0, 3.0):
    assert abs(t["compute_bucket_metrics"](buckets["choice:3-5"], temp)[1] - loss(temp)) < 1e-9
fitted = t["fit_temperature_buckets"](buckets, "repo", "cal")[0]["temperature_by_options"]
assert loss(fitted["choice:3-5"]) < loss(1.0), fitted

# The temperature with the lowest loss makes the ECE worse here. That matters for a choice of one
# label only: a score and a set of labels have no ECE, as in `lemmata calibrate`.
measure, fit = t["compute_bucket_metrics"], t["fit_temperature_buckets"]
samples = [([7.0, 0.0], 0)] * 18 + [([7.0, 0.0], 1)] * 2 + [([2.4, 0.0], 0)] * 20
raw_ece = measure(samples, 1.0)[0]
one = fit({"choice:2": samples, "score:2": samples}, "repo", "cal")[0]
temps = one["temperature_by_options"]
assert measure(samples, temps["choice:2"])[0] <= raw_ece + 1e-9, temps
ece, nll, _ = measure(samples, temps["score:2"])
assert nll < min(measure(samples, i / 100)[1] for i in range(50, 500)) + 1e-6 and ece > raw_ece, temps
assert one["metadata"]["raw_mean_ece"] == round(raw_ece, 6), one
sets = fit({"choice:2": samples}, "repo", "cal", multi_label=True)[0]
assert sets["temperature_by_options"]["choice:2"] == temps["score:2"], sets
assert sets["metadata"]["raw_mean_ece"] is None, sets

# `split_mlm_template` and the default prompts of src/model/native.rs.
def q(kind, instructions, template=None):
    return {"type": kind, "instructions": instructions, "hypothesis_template": template}
assert prompt(q("choice", "Topic", "This is about {label}!")) == ("\nThis is about", "!")
assert prompt(q("noul", "Urgent", "{description}: [MASK]")) == ("\nUrgent:", ".")
assert prompt(q("choice", "Topic", "Topic of the text: ")) == ("\nTopic of the text:", ".")
assert prompt(q("choice", "Topic", " ")) == prompt(q("choice", "Topic")) == ("\nQuestion: Topic\nAnswer:", ".")
assert prompt(q("noul", "Urgent?")) == ("\nQuestion: Urgent?\nAnswer:", ".")
assert prompt(q("noul", "Urgent")) == ("\nStatement: Urgent\nIs the statement true? Answer:", ".")
"#;
    let mut python = Command::new("python3");
    python.args(["-B", "-c", code, TRAIN_PY]);
    stdout_of(python);
}
