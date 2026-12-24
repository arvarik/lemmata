"""What every model worker shares: the protocol with lemmata. src/model/worker.rs is the other side.

lemmata runs `worker_<family>.py <model dir> <repo id> <commit> <device>`. Both sides then write
JSON, one object per line:

    worker   {"ready": {"protocol": 1, "family": .., "repo_id": .., "revision": .., "device": ..,
              "max_input_tokens": .., "versions": {..}}}
    lemmata  {"id": 1, "state": .., "questions": {"<question>": {"type": .., "instructions": .., "criteria": ..}}}
    worker   {"id": 1, "answers": {"<question>": {"probs": {"<option>": 0.9, ..}}}, "input_tokens": 87}
    worker   {"id": 2, "error": {"code": "max_length_exceeded", "message": ".."}}

There is one reply per request, in order. A model that flags its own answers adds "abstain" and
"unbound" to them. An error ends only its own item. The worker ends when its stdin closes.
"""

import json
import os
import platform
import queue
import shutil
import signal
import subprocess
import sys
import threading
import traceback
from functools import partial
from importlib import metadata

PROTOCOL = 1


class ItemError(Exception):
    """The model cannot answer this item, for a reason that has a code."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def main(family, load, stub):
    """Serve one model. `load(model_dir, device)` returns `decide` and the model's input limit in
    tokens (or None), and `decide(state, questions)` returns the answers and the tokens read.
    `stub()` returns the same two for a stand-in without weights, which `--stub` serves."""
    args = sys.argv[1:]
    if args == ["--self-test"]:
        return self_test(family)
    if args[:1] == ["--stub"]:
        args, load = args[1:], lambda model_dir, device: stub()
    model_dir, repo_id, revision, device = args
    # A service manager sends this to lemmata and to the worker at the same moment.
    signal.signal(signal.SIGTERM, lambda *_: end())

    # stdout carries the protocol and nothing else: keep a copy of it, then point descriptor 1 at
    # stderr before any library loads, so whatever Python or C code prints goes there. stdin moves
    # away in the same way, so no library can eat a request.
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    requests = queue.SimpleQueue()
    threading.Thread(target=read_requests, args=(os.dup(0), requests), daemon=True).start()
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)

    def send(line):
        replies.write(line + "\n")
        replies.flush()

    if device == "auto":
        import torch

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    decide, limit = load(model_dir, device)
    ready = {
        "protocol": PROTOCOL,
        "family": family,
        "repo_id": repo_id,
        "revision": revision,
        "device": device,
        "max_input_tokens": limit,
        "versions": versions(),
    }
    send(json.dumps({"ready": ready}))

    while True:
        request = json.loads(requests.get())
        reply = {"id": request["id"]}
        try:
            answers, tokens = decide(request["state"], request["questions"])
            # allow_nan: a NaN from the model is an error of this item, not a broken line.
            line = json.dumps({**reply, "answers": answers, "input_tokens": tokens}, allow_nan=False)
        except ItemError as e:
            line = json.dumps({**reply, "error": {"code": e.code, "message": str(e)}})
        except Exception as e:
            traceback.print_exc()
            line = json.dumps({**reply, "error": {"code": "model_error", "message": f"{type(e).__name__}: {e}"}})
        send(line)


def read_requests(fd, requests):
    with os.fdopen(fd, "rb") as lines:
        for line in lines:
            requests.put(line)
    end()  # lemmata closed the pipe, or was killed.


def end():
    """Stop now, even in the middle of a model load or a forward pass, together with every process
    that the model started."""
    private = os.environ.get("LEMMATA_WORKER_DIR")
    if private:
        shutil.rmtree(private, ignore_errors=True)
    if os.getpgrp() == os.getpid():
        os.kill(0, signal.SIGKILL)
    os._exit(0)


def versions():
    found = {"python": platform.python_version()}
    for name in ("torch", "transformers", "vegaml"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return found


def system_one(model, state, questions):
    """The answers of a model that has the System One API."""
    out = model.system_one(state=state, questions=questions)
    answers = {}
    for name, question in questions.items():
        answer = out["answers"][name]
        if "error" in answer:
            why = answer.get("message")
            if not why and answer["error"] == "max_length_exceeded":
                # Decision 1.0 and 2.0 give only the code.
                why = f"the model reads at most {model.max_input_tokens} tokens"
            raise ItemError(answer["error"], f"question '{name}'" + (f": {why}" if why else ""))
        if question["type"] == "noul":
            answers[name] = {"probs": {"false": 1 - answer["noul"], "true": answer["noul"]}}
        else:
            answers[name] = {"probs": answer["probabilities"]}
    return answers, out["usage"]["input_tokens"]


# --- What follows stands in for a model in `--self-test` and in lemmata's own tests. ---

STUB_LIMIT = 77


def stub_probs(state, question):
    """Option i of k gets the probability (i + 1) / (1 + .. + k), so a lost option order shows."""
    # Libraries print, from Python and from C, and some read stdin. None of it may touch the protocol.
    print("noise from Python")
    os.write(1, b"noise from C\n")
    assert os.read(0, 1) == b"", "a library can read the requests"
    if state == "crash":
        raise RuntimeError("the stub crashed")
    if question["type"] == "choice":
        options = list(question["criteria"])
    elif question["type"] == "score":
        options = [str(level) for level in range(len(question["criteria"]))]
    else:
        options = ["false", "true"]
    total = sum(range(len(options) + 1))
    return {option: float("nan") if state == "nan" else (i + 1) / total for i, option in enumerate(options)}


class StubSystemOne:
    max_input_tokens = STUB_LIMIT

    def system_one(self, state, questions):
        tokens = len(str(state).split())
        answers = {}
        for name, question in questions.items():
            probs = stub_probs(state, question)
            if tokens > STUB_LIMIT:
                answers[name] = {"error": "max_length_exceeded"}
            elif question["type"] == "noul":
                answers[name] = {"noul": probs["true"]}
            else:
                answers[name] = {"probabilities": probs}
        return {"answers": answers, "usage": {"input_tokens": tokens}}


def stub_system_one():
    return partial(system_one, StubSystemOne()), STUB_LIMIT


def self_test(family):
    """Talk to this script and its stub the way lemmata does. Needs no package, model, or network."""
    worker = subprocess.Popen(
        [sys.executable, sys.argv[0], "--stub", "no-model", "org/repo", "0" * 40, "cpu"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    questions = {
        "team": {"type": "choice", "instructions": "Which team?", "criteria": {"sales": "offers", "billing": None}},
        "anger": {"type": "score", "instructions": "How angry?", "criteria": ["calm", "annoyed", "furious"]},
        "leaves": {"type": "noul", "instructions": "Will they leave?"},
    }

    def ask(number, state):
        worker.stdin.write(json.dumps({"id": number, "state": state, "questions": questions}) + "\n")
        worker.stdin.flush()
        reply = json.loads(worker.stdout.readline())
        assert reply["id"] == number, reply
        return reply

    ready = json.loads(worker.stdout.readline())["ready"]
    assert (ready["protocol"], ready["family"], ready["repo_id"]) == (PROTOCOL, family, "org/repo"), ready
    good = ask(1, "I was charged twice.")
    probs = {name: [(o, round(p, 6)) for o, p in a["probs"].items()] for name, a in good["answers"].items()}
    assert probs == {
        "team": [("sales", 0.333333), ("billing", 0.666667)],
        "anger": [("0", 0.166667), ("1", 0.333333), ("2", 0.5)],
        "leaves": [("false", 0.333333), ("true", 0.666667)],
    }, good
    assert good["input_tokens"] > 0, good
    long = ask(2, "word " * 1000)["error"]
    assert long["code"] == "max_length_exceeded" and str(STUB_LIMIT) in long["message"], long
    assert ask(3, "crash")["error"] == {"code": "model_error", "message": "RuntimeError: the stub crashed"}
    assert ask(4, "nan")["error"]["code"] == "model_error"
    # Three bad items later, the worker still answers.
    assert ask(5, "I was charged twice.")["answers"] == good["answers"]
    worker.stdin.close()
    assert worker.wait(timeout=30) == 0
    assert worker.stdout.read() == "", "something else reached stdout"
    print(f"worker_{family}.py: self-test passed")
