#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.9"
# dependencies = []
# ///
"""Runs an external trainer (Axolotl, NVIDIA NeMo AutoModel, or your own) and writes lemmata's
events.jsonl from its log: `step`, `eval`, and `checkpoint` lines, then one `done` or `failed`.

    python3 external_log_bridge.py --config external.json --events events.jsonl -- CMD [ARG ...]
    python3 external_log_bridge.py --run-id ft_1 --events events.jsonl --follow train.log --pid 4242
    python3 external_log_bridge.py --self-test

The trainer's output passes through unchanged. SIGINT, SIGTERM, and SIGHUP go on to every process
the trainer started, and the exit code is the trainer's (128 + N after signal N).
With --follow, the bridge reads the log of a trainer that something else started, until process
--pid ends. It cannot see that trainer's exit code, so `done` needs its end-of-training line.

It reads these log lines, and leaves out every field that a trainer does not print:
  Axolotl 0.22.0 on transformers 5.27.0: the dictionaries that `ProgressCallback.on_log`
      (transformers/trainer_callback.py) prints, with the keys that `log` in
      axolotl/core/trainers/base.py adds, "Saving model checkpoint to", and the tqdm bar.
      https://github.com/axolotl-ai-cloud/axolotl/blob/v0.22.0/src/axolotl/core/trainers/base.py
  NVIDIA NeMo AutoModel: `training {json}` and `validation {json}` from
      nemo_automodel/recipes/decision/train_nemotron_decision.py, at the commit external.json names.
      https://github.com/NVIDIA-NeMo/Automodel
  Your own trainer: any of these, or lemmata events, such as
      {"event": "step", "step": 45, "total_steps": 200, "train_loss": 0.41}

Standard library only, and no network.
"""

import argparse
import fcntl
import io
import json
import math
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time

# A longer line is output, not a log record: it passes through and is not parsed.
MAX_LINE = 65536
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
# `  5%|▌    | 10/200 [00:05<01:35,  2.00it/s]`. A bar with a description ("Loading weights:   3%|") is
# not the training bar.
BAR = re.compile(r"^\d+%\|[^|]*\|\s*(\d+)/(\d+) \[[^\]]*\]")
# `{'loss': '0.41', 'epoch': '0.5'}`. Older transformers print bare numbers and nan.
DICT = re.compile(r"\{'[^{}]*\}")
PAIR = re.compile(r"'([^']+)': '?([^',}]+)'?")
NEMO = re.compile(r"\b(training|validation) (\{.*\})")
NEMO_END = re.compile(r"\[train\] validation accuracy=")
SAVED = re.compile(r"(?:Saving model checkpoint|checkpoint symlink) to (\S+)")
ERROR = re.compile(r"(?:^|[^\w.])([\w.]*(?:Error|Exception|Interrupt)\b.*)")


def number(value):
    """A finite float, or None: JSON has no NaN, and a diverged loss is not a number to plot."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


class Bridge:
    """Turns trainer output into events. `feed` takes the bytes as they arrive, in any pieces."""

    def __init__(self, events, run_id, total_steps=None, logging_steps=None, emit=None):
        self.events, self.run_id, self.emit = events, run_id, emit
        self.total, self.logging_steps = total_steps, logging_steps
        self.start = time.monotonic()
        self.buf, self.overlong = b"", False
        self.step = self.logged = 0
        self.first = None  # (time, step) of the first step event, for the ETA
        self.tokens = None  # (time, tokens so far) of the last step event
        self.best = None
        self.bad_evals = 0
        self.gpu = {}
        self.finished = False
        self.last_line = self.last_error = ""

    def feed(self, data):
        # A carriage return ends a line too: progress bars redraw with it.
        lines = (self.buf + data).replace(b"\r", b"\n").split(b"\n")
        self.buf = lines.pop()
        for line in lines:
            if not self.overlong and len(line) <= MAX_LINE:
                try:
                    self.line(ANSI.sub("", line.decode("utf-8", "replace")).strip())
                except Exception as e:  # a log line must never stop the training
                    print(f"external_log_bridge.py: skipped a log line: {e!r}", file=sys.stderr)
            self.overlong = False
        if len(self.buf) > MAX_LINE:
            self.buf, self.overlong = b"", True

    def line(self, text):
        bar = BAR.match(text)
        if bar:
            n, total = int(bar[1]), int(bar[2])
            self.total = self.total or total  # the training bar comes before any evaluation bar
            # ponytail: an evaluation bar with as many steps as the training looks the same. The
            # configs lemmata writes log every step, so they count log lines instead.
            if not self.logging_steps and total == self.total:
                self.step = max(self.step, n)
            text = text[bar.end() :].strip()  # a log line can follow the bar without a newline
        if not text:
            return
        self.last_line = text[:500]
        error, log = ERROR.search(text), DICT.search(text)
        nemo, saved = NEMO.search(text), SAVED.search(text)
        if error:
            self.last_error = error[1][:500]
        if text.startswith('{"event"'):
            self.own(json.loads(text))
        elif nemo:
            self.nemo(nemo[1], json.loads(nemo[2]))
        elif log:
            self.transformers(dict(PAIR.findall(log[0])))
        elif saved:
            self.write("checkpoint", step=self.step, path=saved[1])
        elif NEMO_END.search(text):
            self.finished = True

    def transformers(self, log):
        epoch = number(log.get("epoch"))
        if "loss" in log:
            self.logged += self.logging_steps or 1
            self.step = max(self.step, self.logged)
            tokens = number(log.get("tokens/total"))
            self.step_event(log["loss"], log.get("learning_rate"), epoch, tokens)
        elif "eval_loss" in log:
            loss = number(log["eval_loss"])
            self.eval_event(loss, epoch=epoch, val_loss=loss)
        elif "train_runtime" in log:
            self.finished = True

    def nemo(self, kind, log):
        self.step = int(log["step"])
        if kind == "training":
            self.step_event(log.get("loss"), log.get("lr"))
        else:
            nll, correct = number(log.get("nll")), number(log.get("correct"))
            # The recipe keeps the checkpoint with the most correct answers, then the lowest NLL.
            rank = None if nll is None or correct is None else (-correct, nll)
            accuracy = number(log.get("accuracy"))
            self.eval_event(rank, val_loss=nll, val_true_nll=nll, val_acc=accuracy)

    def own(self, event):
        kind = event.pop("event")
        event.pop("run_id", None)
        self.finished = self.finished or kind == "done"
        if kind in ("step", "eval", "checkpoint"):
            self.step = int(event.get("step", self.step))
            self.total = event.get("total_steps") or self.total
            fields = {k: number(v) if isinstance(v, float) else v for k, v in event.items()}
            self.write(kind, **fields)

    def step_event(self, loss, lr, epoch=None, tokens=None):
        now, rate, eta = time.monotonic(), None, None
        if tokens is not None:
            if self.tokens and now > self.tokens[0]:
                rate = round((tokens - self.tokens[1]) / (now - self.tokens[0]), 1)
            self.tokens = (now, tokens)
        if self.first is None:
            self.first = (now, self.step)
        elif self.total and self.step > self.first[1]:
            per_step = (now - self.first[0]) / (self.step - self.first[1])
            eta = round(per_step * max(self.total - self.step, 0), 1)
        gpu = {k: v for k, v in self.gpu.items() if k not in ("gpu_name", "gpu_count")}
        self.write(
            "step",
            step=self.step,
            total_steps=self.total,
            epoch=epoch,
            train_loss=number(loss),
            lr=number(lr),
            tok_per_sec=rate,
            **gpu,
            elapsed_s=round(now - self.start, 1),
            eta_s=eta,
        )

    def eval_event(self, rank, **fields):
        """`rank` orders evaluations as the trainer picks its best checkpoint: lower is better."""
        is_best = rank is not None and (self.best is None or rank < self.best)
        self.best = rank if is_best else self.best
        self.bad_evals = 0 if is_best else self.bad_evals + 1
        self.write("eval", step=self.step, **fields, is_best=is_best, bad_evals=self.bad_evals)

    def end(self, code):
        """The last line: `done` for exit code 0, and `failed` for any other."""
        self.feed(b"\n")  # the trainer's last line may have no newline
        fields = {k: self.gpu.get(k) for k in ("gpu_name", "gpu_count", "gpu_vram_total_gb")}
        if code:
            fields["error"] = self.last_error or self.last_line
        self.write(
            "failed" if code else "done",
            step=self.step,
            total_steps=self.total,
            exit_code=code,
            elapsed_s=round(time.monotonic() - self.start, 1),
            **fields,
        )

    def write(self, event, **fields):
        # A loss that is not a number stays, as null: it shows that the training diverged.
        keep = ("train_loss", "val_loss")
        fields = {k: v for k, v in fields.items() if v is not None or k in keep}
        line = json.dumps({"event": event, "run_id": self.run_id, **fields}, allow_nan=False)
        try:
            self.events.write(line + "\n")
            self.events.flush()
        except OSError as e:  # a full disk must not stop the training
            print(f"external_log_bridge.py: cannot write an event: {e}", file=sys.stderr)
        if self.emit:
            self.emit(line)


def sample_gpus(gpu):
    """Keeps `gpu` up to date: the memory of the fullest GPU, and the mean utilization."""
    fields = "--query-gpu=name,memory.used,memory.total,utilization.gpu"
    query = ["nvidia-smi", fields, "--format=csv,noheader,nounits"]
    if os.environ.get("CUDA_VISIBLE_DEVICES"):  # other jobs have the other GPUs
        query.append("--id=" + os.environ["CUDA_VISIBLE_DEVICES"])
    while True:
        try:
            out = subprocess.run(
                query, stdin=subprocess.DEVNULL, capture_output=True, timeout=30
            ).stdout.decode("utf-8", "replace")
        except FileNotFoundError:
            return
        except (OSError, subprocess.SubprocessError):
            out = ""
        rows = [[c.strip() for c in row.split(",")] for row in out.splitlines()]
        rows = [r for r in rows if len(r) == 4 and number(r[1]) is not None and number(r[2])]
        if rows:
            used, total = max((float(r[1]), float(r[2])) for r in rows)
            busy = [u for u in (number(r[3]) for r in rows) if u is not None]
            gpu.update(
                gpu_name=rows[0][0],
                gpu_count=len(rows),
                gpu_vram_gb=round(used / 1024, 1),
                gpu_vram_total_gb=round(total / 1024, 1),
                gpu_util_pct=round(sum(busy) / len(busy)) if busy else None,
            )
        time.sleep(5)


class Output:
    """Our stdout. A reader that went away must not stop the training: we go on without it."""

    def __init__(self, fd=1):
        self.fd, self.line_start = fd, True

    def write(self, data):
        self.line_start = data.endswith(b"\n")
        try:
            while data and self.fd is not None:
                data = data[os.write(self.fd, data) :]
        except OSError:
            self.fd = None

    def event(self, line):
        self.write((b"" if self.line_start else b"\n") + line.encode() + b"\n")


def kill_group(pid, signum):
    try:
        os.killpg(pid, signum)
    except (ProcessLookupError, PermissionError):
        pass


def run(command, bridge, output):
    """Runs the trainer in a process group of its own, so one signal reaches all its processes."""
    child, received = None, []

    def forward(signum, _frame):
        received.append(signum)
        if child is not None:
            kill_group(child.pid, signum)

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(signum) != signal.SIG_IGN:  # under nohup, a hangup stays ignored
            signal.signal(signum, forward)
    try:
        child = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            start_new_session=True,
            # Python holds back what it writes to a pipe, and the log would arrive minutes late.
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    except OSError as e:
        bridge.last_error = f"cannot run {command[0]}: {e.strerror}"
        print(f"external_log_bridge.py: {bridge.last_error}", file=sys.stderr)
        return 127
    for signum in received:  # it arrived before there was a trainer to send it to
        kill_group(child.pid, signum)
    fd, deadline = child.stdout.fileno(), None
    while True:
        # A process that the trainer left behind can hold the pipe open: read 5 s more at most.
        if deadline is None and child.poll() is not None:
            deadline = time.monotonic() + 5
        if select.select([fd], [], [], 0.5)[0]:
            data = os.read(fd, 65536)
            if not data:
                break
            output.write(data)
            bridge.feed(data)
        elif deadline is not None:
            break
        if deadline is not None and time.monotonic() > deadline:
            break
    code = child.wait()
    if received:
        bridge.last_error = f"stopped by {signal.Signals(received[0]).name}"
    if code == 0 and signal.SIGINT in received:
        # On Ctrl-C, Axolotl saves what it has and exits 0: that is not a finished training.
        return 128 + signal.SIGINT
    return code if code >= 0 else 128 - code


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # on Linux, a zombie has ended and waits for its parent
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
            return f.read().rpartition(")")[2].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def follow(path, pid, bridge, output):
    """Reads a growing log until its trainer ends."""
    log = None
    while True:
        running = alive(pid)  # before the read, so the last read has all that the trainer wrote
        if log is None and os.path.exists(path):
            log = open(path, "rb", buffering=0)
        data = log.read(65536) if log else b""
        if data:
            output.write(data)
            bridge.feed(data)
        elif running:
            time.sleep(0.5)
        else:
            break
    bridge.feed(b"\n")
    if not bridge.finished and not bridge.last_error:
        bridge.last_error = f"the trainer ended, and {path} has no end-of-training line"
    return 0 if bridge.finished else 1


def main():
    parser = argparse.ArgumentParser(
        description="Run an external trainer, and write lemmata's events.jsonl from its log."
    )
    parser.add_argument("--events", help="the events.jsonl to write; a new run replaces it")
    parser.add_argument("--config", help="lemmata's external.json, for the run id and the steps")
    parser.add_argument("--run-id", help="the run id, without --config")
    parser.add_argument("--emit-events", action="store_true", help="print each event on stdout too")
    parser.add_argument("--follow", metavar="LOG", help="read this log, instead of a command")
    parser.add_argument("--pid", type=int, help="with --follow: the trainer's process id")
    parser.add_argument("--self-test", action="store_true", help="check the bridge offline, and exit")
    parser.add_argument("command", nargs=argparse.REMAINDER, metavar="-- CMD [ARG ...]")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("external_log_bridge.py self-test passed")
        return 0
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    config = {}
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            config = json.load(f)
    run_id = args.run_id or config.get("run_id")
    if not args.events or not run_id:
        parser.error("--events, and --config or --run-id, are required")
    if bool(command) == bool(args.follow):
        parser.error("give a command after --, or --follow LOG")
    if args.follow and not args.pid:
        parser.error("--follow needs --pid, or the bridge cannot know when the trainer ends")

    # train.py takes this lock too. A second start would move the environment and the checkpoints of a
    # running training away. The lock ends with this process, however that dies.
    folder = os.path.dirname(os.path.abspath(args.events))
    try:
        fcntl.flock(os.open(folder, os.O_RDONLY), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"external_log_bridge.py: another training still writes to {folder}. "
              "Wait until it ends, or stop it.", file=sys.stderr)
        return 1
    except OSError:  # a file system without locks
        pass

    output = Output()
    with open(args.events, "w", encoding="utf-8") as events:
        emit = output.event if args.emit_events else None
        steps = config.get("total_steps"), config.get("logging_steps")
        bridge = Bridge(events, run_id, *steps, emit)
        threading.Thread(target=sample_gpus, args=(bridge.gpu,), daemon=True).start()
        if command:
            code = run(command, bridge, output)
        else:
            code = follow(args.follow, args.pid, bridge, output)
        bridge.end(code)
    return code


# ---------------------------------------------------------------------------
# Self-test. Both logs are real, cut to a few steps: a LoRA run of a tiny Qwen3.5 with Axolotl
# 0.22.0, and one of a tiny Nemotron Decision with NeMo AutoModel.
# ---------------------------------------------------------------------------

AXOLOTL_LOG = """\
\rLoading weights:   0%|          | 0/47 [00:00<?, ?it/s]\rLoading weights: 100%|██████████| 47/47 [00:00<00:00]
[2026-12-24 08:16:58,245] [INFO] [axolotl.utils.data.sft] Maximum number of steps set at 3
Updated tokens: {'eos_token_id': 248046, 'pad_token_id': 248044}.
\r  0%|          | 0/3 [00:00<?, ?it/s][2026-12-24 08:19:10,541] [INFO] [axolotl.core.trainers.base] Running evaluation step...

\r  0%|          | 0/8 [00:00<?, ?it/s]
\r 88%|████████▊ | 7/8 [00:00<00:00, 13.90it/s]\r                       \r
\r             \r{'eval_loss': '12.41', 'eval_runtime': '117.8', 'eval_steps_per_second': '0.068', 'eval_ppl': '2.443e+05', 'memory/max_active (GiB)': '0.44', 'epoch': 0}
\r  0%|          | 0/3 [01:57<?, ?it/s]
\r100%|██████████| 8/8 [00:00<00:00, 13.90it/s]
\r             \r{'loss': '12.33', 'grad_norm': '3.147', 'learning_rate': '0.0001994', 'ppl': '2.258e+05', 'memory/max_allocated (GiB)': '0.45', 'tokens/train_per_sec_per_gpu': '6.04', 'tokens/trainable': 20, 'tokens/total': 1470, 'epoch': '0.3125'}
\r 33%|███▎      | 1/3 [03:14<07:43, 17.18s/it]\r             \r{'loss': 'nan', 'grad_norm': 'nan', 'learning_rate': '5.862e-07', 'tokens/total': 1770, 'epoch': '0.375'}
\r 67%|██████▋   | 2/3 [03:15<05:00, 11.54s/it]\r             \r{'loss': '11.62', 'grad_norm': '3.018', 'learning_rate': '5.862e-07', 'tokens/total': 2066, 'epoch': '2'}
\r100%|██████████| 3/3 [03:34<00:00,  1.42it/s]\r             \r{'eval_loss': '11.76', 'eval_runtime': '1.621', 'eval_ppl': '1.283e+05', 'epoch': '2'}
\r100%|██████████| 3/3 [03:36<00:00,  1.42it/s][2026-12-24 08:22:46,781] [INFO] [axolotl.core.trainers.base] Saving model checkpoint to ../checkpoints/external/checkpoint-3
{'train_runtime': '218.7', 'train_steps_per_second': '0.146', 'train_loss': '11.97', 'epoch': '2'}
\r100%|██████████| 3/3 [03:38<00:00,  6.83s/it]
[2026-12-24 08:22:49,316] [INFO] [axolotl.train] Model successfully saved to ../checkpoints/external"""
AXOLOTL_EVENTS = [
    {"event": "eval", "step": 0, "epoch": 0.0, "val_loss": 12.41, "is_best": True, "bad_evals": 0},
    {"event": "step", "step": 1, "total_steps": 3, "epoch": 0.3125, "train_loss": 12.33, "lr": 0.0001994},
    {"event": "step", "step": 2, "total_steps": 3, "epoch": 0.375, "train_loss": None, "lr": 5.862e-07},
    {"event": "step", "step": 3, "total_steps": 3, "epoch": 2.0, "train_loss": 11.62, "lr": 5.862e-07},
    {"event": "eval", "step": 3, "epoch": 2.0, "val_loss": 11.76, "is_best": True, "bad_evals": 0},
    {"event": "checkpoint", "step": 3, "path": "../checkpoints/external/checkpoint-3"},
    {"event": "done", "step": 3, "total_steps": 3, "exit_code": 0},
]
NEMO_LOG = """\
2026-12-24 08:19:18 | INFO | nemo_automodel.recipes.decision.train_nemotron_decision | validation {"step": 0, "accuracy": 0.3055555555555556, "correct": 11, "nll": 0.9646829896503024, "decisions": 36}
2026-12-24 08:19:18 | INFO | nemo_automodel.components.checkpoint.lifecycle | Updated LOWEST_VAL checkpoint symlink to step_00000000 (val_loss=-10.9904)
2026-12-24 08:19:28 | INFO | nemo_automodel.recipes.decision.train_nemotron_decision | training {"step": 1, "epoch": 1, "loss": 1.68119, "grad_norm": 2.8066, "lr": 0.0001, "seconds": 9.32}
2026-12-24 08:19:29 | INFO | nemo_automodel.recipes.decision.train_nemotron_decision | training {"step": 2, "epoch": 1, "loss": NaN, "grad_norm": NaN, "lr": 1e-05, "seconds": 1.8}
2026-12-24 08:20:02 | INFO | nemo_automodel.recipes.decision.train_nemotron_decision | validation {"step": 2, "accuracy": 0.3055555555555556, "correct": 11, "nll": 0.9652856257226732, "decisions": 36}
2026-12-24 08:20:04 | INFO | nemo_automodel.recipes.decision.train_nemotron_decision | [train] validation accuracy=0.3056 nll=0.9647
"""
NEMO_EVENTS = [
    {
        "event": "eval",
        "step": 0,
        "val_loss": 0.9646829896503024,
        "val_true_nll": 0.9646829896503024,
        "val_acc": 0.3055555555555556,
        "is_best": True,
        "bad_evals": 0,
    },
    {"event": "checkpoint", "step": 0, "path": "step_00000000"},
    {"event": "step", "step": 1, "total_steps": 2, "train_loss": 1.68119, "lr": 0.0001},
    {"event": "step", "step": 2, "total_steps": 2, "train_loss": None, "lr": 1e-05},
    {
        "event": "eval",
        "step": 2,
        "val_loss": 0.9652856257226732,
        "val_true_nll": 0.9652856257226732,
        "val_acc": 0.3055555555555556,
        "is_best": False,
        "bad_evals": 1,
    },
    {"event": "done", "step": 2, "total_steps": 2, "exit_code": 0},
]
# Prints its process id and waits. On Ctrl-C it exits 0, as Axolotl does. With `parent`, it starts
# itself once more, as torchrun does.
FAKE_TRAINER = """\
import os, signal, subprocess, sys, time
if sys.argv[1] == "parent":
    sys.exit(subprocess.call([sys.executable, __file__, "worker"]))
signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
print(os.getpid(), flush=True)
for _ in range(600):  # Python can miss a signal just before a sleep, and then sees it after the sleep
    time.sleep(0.1)
"""


def parse(raw, size, **config):
    """The events of `raw`, fed `size` bytes at a time, and the bridge."""
    out = io.StringIO()
    bridge = Bridge(out, "ft_test", **config)
    for i in range(0, len(raw), size):
        bridge.feed(raw[i : i + size])
    bridge.end(0)

    def not_json(constant):
        raise AssertionError(f"{constant} is not JSON")

    events = [json.loads(line, parse_constant=not_json) for line in out.getvalue().splitlines()]
    for event in events:
        assert event.pop("run_id") == "ft_test"
        for key in ("elapsed_s", "eta_s", "tok_per_sec"):  # these depend on the clock
            assert event.pop(key, 0) >= 0, event
    return events, bridge


def self_test():
    import tempfile

    # Bytes cut anywhere, in the middle of a character or of a number, give the same events.
    for size in (1, 7, 4096, 1 << 20):
        for logging_steps in (1, None):
            events, bridge = parse(AXOLOTL_LOG.encode(), size, logging_steps=logging_steps)
            assert events == AXOLOTL_EVENTS, events
            assert bridge.finished and bridge.last_line.endswith("saved to ../checkpoints/external")
        events, bridge = parse(NEMO_LOG.encode(), size, total_steps=2)
        assert events == NEMO_EVENTS, events
        assert bridge.finished

    # A trainer that logs every 10 steps shows its step in the bar. The bar of an evaluation can
    # look the same, so it does not count when lemmata wrote the config.
    raw = "\r 10%|█         | 10/100 [00:05<00:45,  2.00it/s]\r{'loss': 0.5, 'epoch': 0.1}\n".encode()
    assert parse(raw, 64)[0][0]["step"] == 10
    assert parse(raw, 64, logging_steps=1)[0][0]["step"] == 1

    # Invalid UTF-8, escape codes, a line of 3 MB, broken JSON, and an event of your own trainer.
    raw = b"\xff\xfe\x00 noise\n\x1b[32m{'loss': 0.5, 'epoch': nan}\x1b[0m\n"
    raw += b"x" * 3_000_000 + b"{'loss': 9}\n"
    raw += b'training {"step": }\n{"event": "step"\n[1, 2]\n{"event": "rm"}\n'
    raw += b'{"event": "step", "run_id": "x", "step": 7, "total_steps": 9, "train_loss": NaN, "by": "\xc3\xa9"}\n'
    sys.stderr, stderr = io.StringIO(), sys.stderr
    events, bridge = parse(raw, 65536)
    sys.stderr = stderr
    assert events == [
        {"event": "step", "step": 1, "train_loss": 0.5},
        {"event": "step", "step": 7, "total_steps": 9, "train_loss": None, "by": "é"},
        {"event": "done", "step": 7, "total_steps": 9, "exit_code": 0},
    ], events

    # The whole program: exit codes, signals, an output nobody reads, and a log to follow. A shell
    # starts its background jobs with Ctrl-C ignored, and the bridges below would inherit that.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    with tempfile.TemporaryDirectory() as tmp:
        events_file, trainer = os.path.join(tmp, "events.jsonl"), os.path.join(tmp, "trainer.py")
        log = os.path.join(tmp, "train.log")
        with open(trainer, "w", encoding="utf-8") as f:
            f.write(FAKE_TRAINER)

        def start(*args, stdout=subprocess.PIPE):
            bridge = [sys.executable, os.path.abspath(__file__), "--run-id", "r", "--events", events_file]
            return subprocess.Popen([*bridge, *args], stdout=stdout, stderr=subprocess.DEVNULL)

        def last_event():
            with open(events_file, encoding="utf-8") as f:
                return json.loads(f.read().splitlines()[-1])

        code = "import sys; print({'loss': '0.5'}, end='', flush=True); sys.exit('ValueError: no data')"
        p = start("--emit-events", "--", sys.executable, "-c", code)
        out = p.communicate(timeout=60)[0].decode()
        assert (p.returncode, last_event()["event"]) == (1, "failed"), out
        assert last_event()["error"] == "ValueError: no data", last_event()
        # An event starts a line of its own, also after output without a newline.
        shown = [json.loads(line)["event"] for line in out.splitlines() if line.startswith('{"event"')]
        assert shown == ["step", "failed"], out

        for role, signum, want in (("parent", signal.SIGTERM, 143), ("worker", signal.SIGINT, 130)):
            p = start("--", sys.executable, trainer, role)
            worker = int(p.stdout.readline())
            second = start("--", sys.executable, "-c", "")
            second.communicate(timeout=60)
            assert second.returncode == 1, "a second training started in the same folder"
            p.send_signal(signum)
            p.communicate(timeout=60)
            assert p.returncode == want, (role, p.returncode)
            assert last_event()["error"] == f"stopped by {signum.name}", last_event()
            for _ in range(100):  # macOS shows an ended process until the system removes it
                if alive(worker):
                    time.sleep(0.1)
            assert not alive(worker), "the signal did not reach the trainer's worker"

        read, write = os.pipe()
        os.close(read)
        code = "print('x' * 5_000_000); print({'loss': '0.5'})"
        p = start("--", sys.executable, "-c", code, stdout=write)
        os.close(write)
        p.wait(timeout=60)
        assert (p.returncode, last_event()["event"], last_event()["step"]) == (0, "done", 1)

        ended = subprocess.Popen([sys.executable, "-c", ""])
        ended.wait()
        for text, want in ((AXOLOTL_LOG, (0, "done")), (AXOLOTL_LOG[:1500], (1, "failed"))):
            with open(log, "w", encoding="utf-8") as f:
                f.write(text)
            p = start("--follow", log, "--pid", str(ended.pid))
            p.communicate(timeout=60)
            assert (p.returncode, last_event()["event"]) == want, last_event()


if __name__ == "__main__":
    sys.exit(main())
