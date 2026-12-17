#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "anthropic>=0.40",
#     "boto3>=1.35",
#     "google-genai>=1.0",
#     "openai>=1.40",
# ]
# ///
"""lemmata's teacher runner. Reads queue lines (JSONL) on stdin and writes one answer line per
item on stdout, in the contract `lemmata teacher label` checks:

    {"id", "ground_truth": {question: option}, "teacher_probs"?: {question: {option: p}},
     "teacher_confidence"?: {question: c}, "rationale"?, "cost_usd", "input_tokens",
     "output_tokens", "latency_ms"}

An item the teacher cannot answer in valid JSON after --retries more tries gets {"id", "error"},
which the gate rejects. A provider error (no credentials, no network) stops the run, and lemmata
keeps the answers that arrived.

Providers. Credentials come from the environment, and are never printed or written:
  bedrock:<model-id>                 Amazon Bedrock Converse, with the default AWS credential chain
  anthropic:<model>                  `ant auth login`, or ANTHROPIC_API_KEY
  openai:<model>                     OPENAI_API_KEY
  gemini:<model>                     GEMINI_API_KEY
  vllm:<base-url>|<model>            any OpenAI-compatible server: one call per question, and the
  openai-compat:<base-url>|<model>   top-20 logprobs of the answer letter become teacher_probs.
                                     TEACHER_API_KEY if the server wants a key.
  mock:<first|last|keyword>[,p=P][,cost=USD]   no network and no packages: `python3 teacher.py`

--samples N asks N times and turns the votes into teacher_probs (self-consistency).
The System 1 priors in the queue are not shown to the model, so they cannot anchor it.
"""

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.parse

# USD per million input and output tokens: list prices, and for a model whose rate rises with
# the prompt, the prompt tokens above which a second pair applies. A model id is priced by its
# exact key, once its provider or region prefix (`us.anthropic.`, `models/`) and version or date
# suffix (`-20251001`, `-v1:0`, `@20251101`) are gone, so `gpt-5-pro` is not priced as `gpt-5`.
# --price-in-per-mtok and --price-out-per-mtok override them (Bedrock and regional prices can
# differ). A model with no price is refused under a budget (--require-price, which lemmata passes
# with --max-teacher-usd), and otherwise costs 0, with a warning.
PRICES = {
    "claude-fable-5-2": (8, 40),
    "claude-mythos-5-2": (8, 40),
    "claude-fable-5-1": (10, 50),
    "claude-mythos-5-1": (10, 50),
    "claude-fable-5": (10, 50),
    "claude-mythos-5": (10, 50),
    "claude-opus-5-5": (4, 20),
    "claude-opus-5": (5, 25),
    "claude-opus-4-8": (5, 25),
    "claude-opus-4-7": (5, 25),
    "claude-opus-4-6": (5, 25),
    "claude-opus-4-5": (5, 25),
    "claude-opus-4-1": (15, 75),
    "claude-opus-4": (15, 75),
    "claude-sonnet-5-5": (2, 10),
    "claude-sonnet-5": (2, 10),
    "claude-sonnet-4-6": (3, 15),
    "claude-sonnet-4-5": (3, 15),
    "claude-sonnet-4": (3, 15),
    "claude-haiku-5-5": (0.10, 0.50, 100_000, 0.50, 2.50),
    "claude-haiku-4-5": (1, 5),
    "claude-3-5-haiku": (0.80, 4),
    "gpt-5": (1.25, 10),
    "gpt-5-mini": (0.25, 2),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-4.1": (2, 8),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4o": (2.50, 10),
    "gpt-4o-mini": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.0-flash": (0.10, 0.40),
}

SYSTEM = (
    "You label data for training a text classifier. Read the item, then answer every question "
    "with exactly one of its option keys. Reply with one JSON object and nothing else: "
    '{"labels": {"<question id>": "<option key>"}, "confidence": {"<question id>": '
    '<probability from 0 to 1 that the label is right>}, "rationale": "<one sentence>"}'
)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class Unanswerable(Exception):
    """This item gets an error line; the run goes on."""


def warn(message):
    print(f"teacher: {message}", file=sys.stderr, flush=True)


def price_key(model):
    """The PRICES key of a model id: `us.anthropic.claude-haiku-4-5-20251001-v1:0` -> `claude-haiku-4-5`."""
    key = model.strip().lower().split("@")[0].removeprefix("models/")
    key = re.sub(r"^(?:(?:us|us-gov|eu|apac|jp|au|global)\.)?(?:anthropic\.)?", "", key)
    key = re.sub(r"-v\d+(?::\w+)*$", "", key)
    return re.sub(r"-\d{8}$", "", key)


def price_for(model, price_in=None, price_out=None, require=False):
    """The price `cost` charges for `model`: the flags' prices, else its list price. A model with
    no price is refused when `require` (a budget is enforced), and otherwise costs 0."""
    price = PRICES.get(price_key(model), (None, None))
    if price_in is not None or price_out is not None:
        # The flags set one rate for every prompt length.
        price = (price[0] if price_in is None else price_in, price[1] if price_out is None else price_out)
    if None not in price:
        return price
    if require:
        sys.exit(
            f"teacher: no list price for {model!r}, so --max-teacher-usd cannot be enforced. "
            "Pass --price-in-per-mtok and --price-out-per-mtok (USD per million tokens)"
        )
    warn(f"no price for {model!r}: cost_usd counts 0 for it. Pass --price-in-per-mtok and --price-out-per-mtok")
    return tuple(p or 0.0 for p in price)


def cost(price, tokens_in, tokens_out):
    """USD for one call at a `price_for` price."""
    price_in, price_out, *long_prompt = price
    if long_prompt and tokens_in > long_prompt[0]:
        price_in, price_out = long_prompt[1:]
    return (tokens_in * price_in + tokens_out * price_out) / 1e6


def options(q):
    """A question's (option key, description) pairs, keyed as lemmata keys them."""
    criteria = q.get("criteria")
    if q["type"] == "choice":
        if isinstance(criteria, dict):
            return [(k, v if isinstance(v, str) else "") for k, v in criteria.items()]
        pairs = [str(c).partition(":") for c in criteria or []]
        return [(k.strip(), d.strip()) for k, _, d in pairs]
    if q["type"] == "score":
        levels = criteria if isinstance(criteria, list) else ["", "", ""]
        return [(str(i), str(text)) for i, text in enumerate(levels)]
    described = {}
    if isinstance(criteria, dict):
        described = {k: str(v) for k, v in criteria.items()}
    elif isinstance(criteria, list):
        described = dict(
            (k.strip().lower(), d.strip()) for k, _, d in (str(c).partition(":") for c in criteria)
        )
    return [(k, described.get(k, "")) for k in ("false", "true")]


def split_spec(spec):
    """(provider, base URL or None, model) of a --teacher spec."""
    provider, _, model = spec.partition(":")
    if provider in ("vllm", "openai-compat"):
        base_url, _, model = model.partition("|")
        return provider, base_url, model
    return provider, None, model


def base_url_problem(url):
    """Why a base URL is refused, or None. It must not carry a secret: keys go in TEACHER_API_KEY."""
    try:
        parts = urllib.parse.urlsplit(url)
        fine = parts.scheme in ("http", "https") and parts.hostname and not any(c in url for c in "@?#")
    except ValueError:
        fine = False
    if fine:
        return None
    return (
        "the base URL must be http(s)://host[:port][/path], with no user, password, query, or "
        "fragment. Put an API key in TEACHER_API_KEY"
    )


def state_text(item):
    state = item.get("state")
    if isinstance(state, str):
        return state
    if isinstance(state, dict) and list(state) == ["text"]:
        return str(state["text"])
    return json.dumps(state, ensure_ascii=False)


def user_prompt(item, questions):
    lines = ["Item:", state_text(item), "", "Questions:"]
    for qid, q in questions.items():
        lines.append(f"{json.dumps(qid)} ({q['type']}): {q.get('instructions', '')}")
        for key, desc in options(q):
            lines.append(f"  - {json.dumps(key)}" + (f": {desc}" if desc else ""))
    return "\n".join(lines)


def parse(text, questions):
    """The labels, confidences, and rationale of a JSON reply. ValueError when it is not one."""
    found = re.search(r"\{.*\}", text or "", re.S)
    if not found:
        raise ValueError("no JSON object in the reply")
    reply = json.loads(found.group(0))
    said = reply.get("labels") or reply.get("ground_truth") or {}
    labels = {}
    for qid, q in questions.items():
        answer = str(said.get(qid, "")).strip().lower()
        key = next((k for k, _ in options(q) if k.lower() == answer), None)
        if key is None:
            raise ValueError(f"{qid}: {said.get(qid)!r} is not an option")
        labels[qid] = key
    confidence = {
        qid: float(c)
        for qid, c in (reply.get("confidence") or {}).items()
        if qid in questions and isinstance(c, (int, float)) and 0 <= c <= 1
    }
    rationale = reply.get("rationale")
    return {"labels": labels, "confidence": confidence, "rationale": rationale}


def letter_probs(top, n):
    """Probabilities of the first n option letters, from (token, logprob) pairs."""
    mass = [0.0] * n
    for token, logprob in top:
        letter = token.strip().upper()
        if len(letter) == 1 and letter in LETTERS[:n]:
            mass[LETTERS.index(letter)] += math.exp(logprob)
    total = sum(mass)
    return [m / total for m in mass] if total > 0 else None


def vote(results, questions):
    """Self-consistency: the vote shares become teacher_probs, and the winner's share confidence."""
    voted = {"labels": {}, "probs": {}, "confidence": {}, "rationale": results[0].get("rationale")}
    for qid, q in questions.items():
        keys = [k for k, _ in options(q)]
        shares = {k: round(sum(r["labels"][qid] == k for r in results) / len(results), 6) for k in keys}
        best = max(keys, key=lambda k: shares[k])
        voted["labels"][qid], voted["probs"][qid], voted["confidence"][qid] = best, shares, shares[best]
    return voted


def json_provider(provider, model):
    """ask(system, user) -> (reply text, or None when the model declined; input tokens; output tokens)."""
    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic()

        def ask(system, user):
            r = client.messages.create(
                model=model, max_tokens=4096, system=system, messages=[{"role": "user", "content": user}]
            )
            text = None if r.stop_reason == "refusal" else "".join(b.text for b in r.content if b.type == "text")
            return text, r.usage.input_tokens, r.usage.output_tokens

        return ask
    if provider == "bedrock":
        import boto3

        client = boto3.client("bedrock-runtime")

        def ask(system, user):
            r = client.converse(
                modelId=model,
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig={"maxTokens": 4096},
            )
            text = "".join(c.get("text", "") for c in r["output"]["message"]["content"])
            return text, r["usage"]["inputTokens"], r["usage"]["outputTokens"]

        return ask
    if provider == "openai":
        from openai import OpenAI

        client = OpenAI()

        def ask(system, user):
            r = client.chat.completions.create(
                model=model,
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            return r.choices[0].message.content, r.usage.prompt_tokens, r.usage.completion_tokens

        return ask
    if provider == "gemini":
        from google import genai
        from google.genai import types

        client = genai.Client()

        def ask(system, user):
            r = client.models.generate_content(
                model=model,
                contents=user,
                config=types.GenerateContentConfig(system_instruction=system, response_mime_type="application/json"),
            )
            u = r.usage_metadata
            thoughts = getattr(u, "thoughts_token_count", 0) or 0
            return r.text, u.prompt_token_count or 0, (u.candidates_token_count or 0) + thoughts

        return ask
    sys.exit(f"teacher: unknown provider {provider!r}. Use bedrock, anthropic, openai, gemini, vllm, openai-compat, or mock")


def logprob_provider(base_url, model):
    """ask(prompt) -> ((token, logprob) pairs of the first answer token, input tokens, output tokens)."""
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=os.environ.get("TEACHER_API_KEY", "EMPTY"))

    def ask(prompt):
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1,
            temperature=0,
            logprobs=True,
            top_logprobs=20,
        )
        lp = r.choices[0].logprobs
        top = [(t.token, t.logprob) for t in lp.content[0].top_logprobs] if lp and lp.content else []
        return top, (r.usage.prompt_tokens if r.usage else 0), (r.usage.completion_tokens if r.usage else 0)

    return ask


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--teacher", help="<provider>:<model>, as listed above")
    parser.add_argument("--samples", type=int, default=1, help="answers per item; votes become teacher_probs")
    parser.add_argument("--retries", type=int, default=2, help="more tries for a reply that is not valid JSON")
    parser.add_argument("--price-in-per-mtok", type=float, help="USD per million input tokens")
    parser.add_argument("--price-out-per-mtok", type=float, help="USD per million output tokens")
    parser.add_argument(
        "--require-price",
        action="store_true",
        help="refuse a model with no list price unless both prices are given (lemmata passes it with --max-teacher-usd)",
    )
    parser.add_argument("--self-test", action="store_true", help="check the parsers offline, then exit")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    if not args.teacher or ":" not in args.teacher:
        parser.error("--teacher <provider>:<model> is required")
    # Only the model name is ever printed: a base URL could carry a secret.
    provider, base_url, model = split_spec(args.teacher)
    if not model:
        parser.error("--teacher takes <provider>:<model>, or <provider>:<base-url>|<model>")
    if base_url is not None and base_url_problem(base_url):
        sys.exit(f"teacher: {base_url_problem(base_url)}")
    samples = max(args.samples, 1)

    # Before any client is built: an unpriced model under a budget stops here.
    price = (0.0, 0.0)
    if provider != "mock":
        price = price_for(model, args.price_in_per_mtok, args.price_out_per_mtok, args.require_price)

    def charge(spend, tokens_in, tokens_out):
        spend["input_tokens"] += tokens_in
        spend["output_tokens"] += tokens_out
        spend["cost_usd"] += cost(price, tokens_in, tokens_out)

    if provider == "mock":
        rule, *settings = model.split(",")
        if rule not in ("first", "last", "keyword"):
            parser.error("mock:<rule> takes first, last, or keyword")
        setting = dict(s.split("=", 1) for s in settings)
        p = float(setting["p"]) if "p" in setting else None
        flat_cost = float(setting.get("cost", 0))

        def call(item, questions, spend):
            spend["cost_usd"] += flat_cost
            text = state_text(item).lower()
            labels, probs = {}, {}
            for qid, q in questions.items():
                keys = [k for k, _ in options(q)]
                hits = [k for k in keys if k.lower() in text] if rule == "keyword" else []
                labels[qid] = hits[0] if hits else keys[-1 if rule == "last" else 0]
                rest = round((1 - p) / (len(keys) - 1), 6) if p is not None and len(keys) > 1 else 0.0
                probs[qid] = {k: p if k == labels[qid] else rest for k in keys}
            if p is None:
                return {"labels": labels}
            return {"labels": labels, "probs": probs, "confidence": {qid: p for qid in questions}}

    elif provider in ("vllm", "openai-compat"):
        if samples > 1:
            warn("logprob providers give teacher_probs already: --samples is ignored")
            samples = 1
        ask = logprob_provider(base_url, model)

        def call(item, questions, spend):
            labels, probs, confidence = {}, {}, {}
            for qid, q in questions.items():
                opts = options(q)
                if len(opts) > len(LETTERS):
                    # ponytail: one letter per option caps logprob providers at 26 options; JSON providers have no cap
                    raise Unanswerable(f"{qid} has more than 26 options: use a JSON provider")
                listed = [f"{LETTERS[i]}. {k}" + (f": {d}" if d else "") for i, (k, d) in enumerate(opts)]
                prompt = "\n".join(
                    ["Item:", state_text(item), "", f"Question: {q.get('instructions', '')}", *listed, "",
                     "Answer with the letter of the right option only."]
                )
                top, tokens_in, tokens_out = ask(prompt)
                charge(spend, tokens_in, tokens_out)
                shares = letter_probs(top, len(opts))
                if shares is None:
                    raise Unanswerable(f"{qid}: no option letter among the top logprobs")
                probs[qid] = {k: round(s, 6) for (k, _), s in zip(opts, shares)}
                labels[qid] = max(probs[qid], key=probs[qid].get)
                confidence[qid] = probs[qid][labels[qid]]
            return {"labels": labels, "probs": probs, "confidence": confidence}

    else:
        ask = json_provider(provider, model)

        def call(item, questions, spend):
            problem = None
            for _ in range(max(args.retries, 0) + 1):
                text, tokens_in, tokens_out = ask(SYSTEM, user_prompt(item, questions))
                charge(spend, tokens_in, tokens_out)
                if text is None:
                    raise Unanswerable("the model declined to answer")
                try:
                    return parse(text, questions)
                except (ValueError, AttributeError, TypeError) as e:
                    problem = e
            raise Unanswerable(f"no valid answer in {args.retries + 1} tries ({problem})")

    for line in sys.stdin:
        if not line.strip():
            continue
        item = json.loads(line)
        started = time.monotonic()
        spend = {"cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}
        out = {"id": item.get("id")}
        try:
            questions = item["schema"]
            results = [call(item, questions, spend) for _ in range(samples)]
            answer = vote(results, questions) if samples > 1 else results[0]
            out["ground_truth"] = answer["labels"]
            for field, key in (("probs", "teacher_probs"), ("confidence", "teacher_confidence"), ("rationale", "rationale")):
                if answer.get(field):
                    out[key] = answer[field]
        except Unanswerable as e:
            out["error"] = str(e)
            warn(f"{item.get('id')}: {e}")
        out.update(spend, cost_usd=round(spend["cost_usd"], 8), latency_ms=round((time.monotonic() - started) * 1000))
        print(json.dumps(out, ensure_ascii=False), flush=True)


def self_test():
    questions = {
        "dept": {"type": "choice", "instructions": "Team?", "criteria": ["billing: money", "technical"]},
        "level": {"type": "score", "instructions": "Urgency?", "criteria": ["low", "mid", "high"]},
        "escalate": {"type": "noul", "instructions": "Escalate?", "criteria": {"true": "urgent"}},
    }
    assert [k for k, _ in options(questions["dept"])] == ["billing", "technical"]
    assert options(questions["escalate"]) == [("false", ""), ("true", "urgent")]
    reply = '```json\n{"labels": {"dept": "Billing", "level": 2, "escalate": true}, "confidence": {"dept": 0.9, "level": 7}}\n```'
    got = parse(reply, questions)
    assert got["labels"] == {"dept": "billing", "level": "2", "escalate": "true"}, got
    assert got["confidence"] == {"dept": 0.9}, got
    for bad in ("no json here", '{"labels": {"dept": "sales", "level": 0, "escalate": false}}'):
        try:
            parse(bad, questions)
            raise AssertionError(f"parsed {bad!r}")
        except ValueError:
            pass
    shares = letter_probs([(" A", math.log(0.6)), ("A", math.log(0.1)), ("B", math.log(0.3)), ("The", 0.0)], 2)
    assert [round(s, 6) for s in shares] == [0.7, 0.3], shares
    assert letter_probs([("Z", 0.0)], 2) is None
    voted = vote([{"labels": {"dept": d}} for d in ("technical", "billing", "technical")], {"dept": questions["dept"]})
    assert voted["labels"] == {"dept": "technical"} and voted["probs"]["dept"] == {"billing": 0.333333, "technical": 0.666667}
    assert split_spec("vllm:http://h:8000/v1|Qwen/Qwen3-32B") == ("vllm", "http://h:8000/v1", "Qwen/Qwen3-32B")
    assert split_spec("anthropic:claude-opus-5-5") == ("anthropic", None, "claude-opus-5-5")
    for url in ("http://u:p@h/v1", "https://h/v1?api_key=k", "https://h/v1#k", "h:8000/v1", "ftp://h/v1"):
        assert base_url_problem(url), url
    assert base_url_problem("https://h:8000/v1") is None
    # Prices: an exact key, once the provider or region prefix and version or date suffix go.
    for model, key in (
        ("us.anthropic.claude-haiku-5-5", "claude-haiku-5-5"),
        ("global.anthropic.claude-opus-5-5", "claude-opus-5-5"),
        ("anthropic.claude-haiku-4-5-20251001-v1:0", "claude-haiku-4-5"),
        ("claude-opus-4-5@20251101", "claude-opus-4-5"),
        ("models/gemini-2.5-pro", "gemini-2.5-pro"),
        ("claude-opus-5-5", "claude-opus-5-5"),
    ):
        assert price_key(model) == key and key in PRICES, model
    # An id that contains a priced key is another model: gpt-5-pro is not priced as gpt-5.
    for model in ("gpt-5-pro", "o3", "o4-mini", "gemini-3-pro-preview", "gpt-4o-2024-05-13"):
        assert price_key(model) not in PRICES, model
    # Under a budget, a model with no price is refused, unless both prices are given.
    try:
        price_for("gpt-5-pro", require=True)
        raise AssertionError("gpt-5-pro was priced")
    except SystemExit as e:
        assert "--price-in-per-mtok" in str(e) and "--price-out-per-mtok" in str(e), e
    assert price_for("gpt-5-pro", 15, 120, require=True) == (15, 120)
    # Without a budget it costs 0, with a warning.
    import contextlib
    import io

    with contextlib.redirect_stderr(io.StringIO()) as err:
        assert price_for("o3") == (0.0, 0.0)
    assert "no price for 'o3'" in err.getvalue(), err.getvalue()
    # Haiku 5.5 bills a prompt over 100K tokens at its higher rates; the flags set one rate.
    haiku = price_for("us.anthropic.claude-haiku-5-5", require=True)
    assert math.isclose(cost(haiku, 100_000, 10_000), 0.015)
    assert math.isclose(cost(haiku, 100_001, 10_000), (100_001 * 0.50 + 10_000 * 2.50) / 1e6)
    assert math.isclose(cost(price_for("claude-haiku-5-5", 1, 2), 200_000, 0), 0.2)
    # A provider's reply goes through main's loop, and its tokens are charged at the model's price.
    reply = '{"labels": {"dept": "billing", "level": "2", "escalate": "true"}}'
    saved = json_provider, sys.argv, sys.stdin, sys.stdout
    globals()["json_provider"] = lambda provider, model: lambda system, user: (reply, 1000, 100)
    sys.argv = ["teacher.py", "--teacher", "anthropic:claude-haiku-4-5", "--require-price"]
    sys.stdin = io.StringIO(json.dumps({"id": "t1", "state": "refund", "schema": questions}) + "\n")
    sys.stdout = io.StringIO()
    try:
        main()
        out = json.loads(sys.stdout.getvalue())
    finally:
        globals()["json_provider"], sys.argv, sys.stdin, sys.stdout = saved
    assert out.get("ground_truth", {}).get("dept") == "billing", out
    assert math.isclose(out["cost_usd"], (1000 * 1 + 100 * 5) / 1e6), out
    print("teacher.py self-test passed")


if __name__ == "__main__":
    main()
