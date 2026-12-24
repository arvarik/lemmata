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
    let code = r#"
import contextlib, io, json, runpy, sys
from pathlib import Path
from types import SimpleNamespace

t = SimpleNamespace(**runpy.run_path(sys.argv[1]))
root = Path(sys.argv[2])
t.write_tiny_base(root / "nli", "nli_cross_encoder")
t.write_tiny_base(root / "laya", "laya_joint_decision")

def train(name, base, paradigm, *flags, **bundle):
    t.write_tiny_bundle(root / name / "bundle", paradigm, **bundle)
    log = io.StringIO()
    with contextlib.redirect_stderr(log):
        assert t.train_tiny(root / base, root / name / "bundle", root / name, *flags) == 0
    history = (root / name / "artifacts" / "metrics_history.jsonl").read_text().splitlines()
    return [json.loads(r) for r in history], t.read_manifest(root / name), log.getvalue()

# `train_loss` is the mean of the batches since the last eval, also across an epoch's end.
flags = ("--patience", "99", "--eval-steps")
every, _, _ = train("every", "nli", "nli_cross_encoder", *flags, "1", epochs=2, grad_accum=1)
fourth, _, _ = train("fourth", "nli", "nli_cross_encoder", *flags, "4", epochs=2, grad_accum=1)
losses = [r["train_loss"] for r in every]
assert len(losses) == 12 and len(fourth) == 3
for i, r in enumerate(fourth):
    assert abs(r["train_loss"] - sum(losses[4 * i : 4 * i + 4]) / 4) < 2e-6, (i, losses, fourth)
assert {"val_nll", "val_true_nll", "val_accuracy", "val_macro_f1", "val_ece"} <= set(every[0])

# An epoch of one batch: its loss counts in full, whatever number of batches a group may have.
heads = [
    train(f"accum{n}", "nli", "direct_classifier", "--eval-steps", "99", batch_size=32, grad_accum=n)[1]
    ["artifacts"]["direct_head_sha256"]
    for n in (1, 4)
]
assert heads[0] == heads[1], heads

# Multi-label runs report how good the answer sets are, and fit a temperature.
history, manifest, _ = train("multi", "nli", "nli_cross_encoder", multi_label=True)
assert {"val_micro_f1", "val_exact_match"} <= set(history[-1]), history
assert "choice:2" in manifest["results"]["cal_post_temp"]["fitted_temperatures"], manifest

# Nine Laya options of seven tokens, and 16 for the question, overflow the model's 64.
def question(options):
    return {"type": "choice", "instructions": "Team",
            "criteria": {f"w{i}": "w1 w2 w3 w4" for i in range(options)}}
_, manifest, log = train("wide", "laya", "laya_joint_decision", schema={"team": question(9)})
assert manifest["base_model"]["head_max_len"] == 9 * 7 + 16, manifest["base_model"]
assert "'team'" in log and "22 training examples" in log, log

# Forty options do not fit in its 128 tokens at all.
schema = {"team": question(2), "topic": question(40)}
try:
    train("too_wide", "laya", "laya_joint_decision", schema=schema)
except SystemExit as e:
    assert "'topic'" in str(e) and "--max-len" in str(e), e
else:
    raise AssertionError("trained without the question that does not fit")
"#;
    let Some(find) = uv(&["python", "find", "--script", TRAIN_PY]) else {
        return;
    };
    let root = super::tmp("train_loop");
    let mut python = Command::new(stdout_of(find));
    python
        .args(["-B", "-c", code, TRAIN_PY])
        .arg(&root)
        .env("HF_HUB_OFFLINE", "1");
    stdout_of(python);
    std::fs::remove_dir_all(root).unwrap();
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
