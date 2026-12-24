# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "torch==2.13.0",
#   "transformers==5.27.1",
#   "vegaml==0.20.8",
# ]
#
# [tool.uv]
# exclude-newer = "2026-12-15T00:00:00Z"  # pins what the packages above bring along
#
# [[tool.uv.index]]
# name = "pytorch"
# url = "https://download.pytorch.org/whl/cu126"  # lemmata puts the wheels for this machine here
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch" }
# ///
"""Serves nandakishorm/vega-U, with its reader Qwen/Qwen3.5-0.8B in `<model dir>/backbone`.
Check: python3 worker_vega.py --self-test"""

from functools import partial

from lemmata_worker import STUB_LIMIT, ItemError, main, stub_probs


def load(model_dir, device):
    import vegaml

    model = vegaml.load(model_dir, device=device, mode="engine")
    return partial(decide, model, partial(check_lengths, model.engine)), model.engine.cfg["max_len"]


def decide(model, check, state, questions):
    # vega calls a noul question "boolean".
    asked = {name: {**q, "type": "boolean"} if q["type"] == "noul" else q for name, q in questions.items()}
    check(state, asked)
    out = model.decide(state, asked)
    answers = {}
    for name, question in questions.items():
        answer = out["answers"][name]
        probs = answer["probs"]
        if question["type"] == "noul":
            probs = {"false": probs["False"], "true": probs["True"]}
        answers[name] = {"probs": probs, "abstain": answer["abstain"], "unbound": answer["unbound"]}
    return answers, out["n_tokens"]


def check_lengths(engine, state, questions):
    """vegaml cuts a text, an instruction, or an option that is too long, and does not say so. Build
    each prompt with and without its limits, and refuse the item when a part differs."""
    from vegaml._common import build_prompt, serialize_state

    tokenizer, cfg, no_limit = engine.perc.tok, engine.cfg, 1 << 40
    text = serialize_state(state)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    for name, question in questions.items():
        build = partial(build_prompt, tokenizer, text, engine._internal(question), state_ids=ids)
        query_first = cfg.get("query_first_max_state", 0)
        _, read = build(cfg["max_len"], opt_max_tokens=cfg["opt_max_tokens"], query_first_max_state=query_first)
        _, full = build(no_limit, opt_max_tokens=no_limit, ins_max_tokens=no_limit, query_first_max_state=query_first)
        parts = [("the text", read["state"], full["state"]), ("the instructions", read["question"], full["question"])]
        parts += [(f"option {i + 1}", r, f) for i, (r, f) in enumerate(zip(read["options"], full["options"]))]
        for part, (a, b), (c, d) in parts:
            if b - a < d - c:
                why = f"the model reads only {b - a} of the {d - c} tokens of {part}"
                raise ItemError("max_length_exceeded", f"question '{name}': {why}")


class Stub:
    def decide(self, state, questions):
        answers = {}
        for name, question in questions.items():
            boolean = question["type"] == "boolean"
            probs = stub_probs(state, {**question, "type": "noul"} if boolean else question)
            if boolean:
                probs = {"False": probs["false"], "True": probs["true"]}
            answers[name] = {"probs": probs, "abstain": True, "unbound": False}
        return {"answers": answers, "n_tokens": len(state.split())}


def stub_check(state, questions):
    if len(state.split()) > STUB_LIMIT:
        raise ItemError("max_length_exceeded", f"over {STUB_LIMIT} tokens")


main("vega", load, lambda: (partial(decide, Stub(), stub_check), STUB_LIMIT))
