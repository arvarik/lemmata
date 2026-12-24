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

An item the teacher cannot answer in valid JSON after --retries more tries gets {"id", "error"}.
An item that no try can answer (too long, against the content policy, malformed) gets {"id",
"terminal_error"}. The gate rejects both, and a rerun asks for them again only with --retry-errors.

A transient provider error (HTTP 408, 409, 424, 425, 429, or 5xx, a timeout, a lost connection) is
tried again after a growing wait, or after its Retry-After. An item that still fails gets no line,
and the run ends with an error, so a rerun asks for it again. When the provider refuses an item for
another reason, one small request tells whose fault it is: if that is refused too (a bad key, bill,
or model name), the run stops at once. lemmata keeps the answers that arrived. A line with a null id
only reports a cost: what was paid for an item before it failed.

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
import email.utils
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

# A request is tried TRIES times in all, with waits that double from 2 s: together they outlast a
# per-minute rate limit. A Retry-After can make them longer, up to MAX_WAIT seconds for one request.
TRIES, MAX_WAIT = 6, 600
# Seconds until a request with no reply counts as lost.
TIMEOUT = 600
# The run stops after this many items in a row that failed all their tries: the provider is down.
IN_A_ROW = 5
# When a provider refuses an item, this small one tells whether the item is at fault or the setup.
# ponytail: one more request per refused item. A list of the providers' error texts would save it,
# but such a list is never complete, and a wrong match would blame every item for a bad setup.
CONTROL = {"state": "Thank you!", "schema": {"thanks": {"type": "noul", "instructions": "Does the writer say thanks?"}}}


class Unanswerable(Exception):
    """This item gets an error line; the run goes on."""

    field = "error"


class Terminal(Unanswerable):
    """The item itself is at fault, so asking again cannot help."""

    field = "terminal_error"


class NoLine(Exception):
    """(fault, text) of a provider error that is not known to be this item's fault: no line for it."""


def warn(message):
    print(f"teacher: {message}", file=sys.stderr, flush=True)


def http(e):
    """(status, headers) of the HTTP reply behind an SDK's exception; (None, {}) without one."""
    response = getattr(e, "response", None)
    if isinstance(response, dict):  # botocore
        meta = response.get("ResponseMetadata", {})
        return meta.get("HTTPStatusCode"), meta.get("HTTPHeaders", {})
    # anthropic and openai set status_code, google-genai sets code.
    said = (getattr(e, "status_code", None), getattr(e, "code", None))
    return next((s for s in said if isinstance(s, int)), None), getattr(response, "headers", None) or {}


def fault(e, text):
    """Why a request failed: "busy" (another try can work), "setup" (the key, the bill, or the model's
    name: no item can be answered), or "refused" (the item or the setup: CONTROL tells which)."""
    status, _ = http(e)
    if status is None:  # a lost connection, or an error of the SDK itself
        lost = {"APIConnectionError", "TransportError", "HTTPClientError", "ConnectionError", "TimeoutError"}
        return "busy" if lost & {c.__name__ for c in type(e).__mro__} else "refused"
    if status in (401, 402, 404) or getattr(e, "code", None) == "insufficient_quota":
        return "setup"
    # A 429 with this text is over the per-minute limit all by itself, so no wait can help it.
    if status == 429 and "request too large" in text.lower():
        return "refused"
    return "busy" if status in (408, 409, 424, 425, 429) or status >= 500 else "refused"


def retry_after(e):
    """The seconds a provider's Retry-After header asks for, as a number or an HTTP date, or 0."""
    said = http(e)[1].get("retry-after") or ""
    try:
        return max(0.0, float(said))
    except ValueError:
        pass
    try:
        return max(0.0, email.utils.parsedate_to_datetime(said).timestamp() - time.time())
    except (TypeError, ValueError):
        return 0.0


def patient(ask):
    """`ask`, with one policy for every provider's errors. The SDKs' own retries are off: they
    would multiply these, and one of them sleeps for as long as any Retry-After says."""

    def asking(*prompt):
        waited = 0
        for n in range(1, TRIES + 1):
            try:
                return ask(*prompt)
            except Exception as e:
                text = " ".join(f"{type(e).__name__}: {e}".split())
                kind, wait = fault(e, text), max(2**n, retry_after(e))
                text, waited = text[:300], waited + wait
                if kind != "busy" or n == TRIES or waited > MAX_WAIT:
                    raise NoLine(kind, text) from None
                warn(f"trying again in {wait:.0f} s after {text}")
                time.sleep(wait)

    return asking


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


def objects(text):
    """The JSON objects in `text`, whatever prose is around them. A <think> block is skipped, to the
    end when it is not closed. A closing tag alone ends a thought that began before the text."""
    found, at = [], 0
    marks = re.compile(r"\{|<(/?)think(?:ing)?>", re.I)
    while mark := marks.search(text, at):
        at = mark.end()
        if mark[1] is None:
            try:
                value, at = json.JSONDecoder().raw_decode(text, mark.start())
                found.append(value)
            except (ValueError, RecursionError):
                pass  # a brace in the prose
        elif mark[1]:
            found.clear()
        else:
            at = next((m.end() for m in marks.finditer(text, at) if m[1]), len(text))
    return found


def parse(text, questions):
    """The labels, confidences, and rationale of a reply. ValueError when it answers no question
    set. Of several JSON objects that do, the last counts: a model corrects itself by repeating it."""
    problem, answer = "no JSON object in the reply", None
    for reply in objects(text):
        try:
            answer = read_answer(reply, questions)
        except (ValueError, AttributeError, TypeError, RecursionError) as e:
            problem = e
    if answer is None:
        raise ValueError(problem)
    return answer


def read_answer(reply, questions):
    """`parse`, for one JSON object."""
    said = reply.get("labels") or reply.get("ground_truth") or {}
    labels = {}
    for qid, q in questions.items():
        answer = str(said.get(qid, "")).strip().lower()
        if q["type"] == "noul":
            answer = {"yes": "true", "1": "true", "no": "false", "0": "false"}.get(answer, answer)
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
    return {"labels": labels, "confidence": confidence, "rationale": rationale if isinstance(rationale, str) else None}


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

        client = anthropic.Anthropic(max_retries=0)

        def ask(system, user):
            r = client.messages.create(
                model=model, max_tokens=4096, system=system, messages=[{"role": "user", "content": user}]
            )
            text = None if r.stop_reason == "refusal" else "".join(b.text for b in r.content if b.type == "text")
            return text, r.usage.input_tokens, r.usage.output_tokens

        return ask
    if provider == "bedrock":
        import boto3
        from botocore.config import Config

        client = boto3.client(
            "bedrock-runtime", config=Config(retries={"total_max_attempts": 1}, read_timeout=TIMEOUT)
        )

        def ask(system, user):
            r = client.converse(
                modelId=model,
                system=[{"text": system}],
                messages=[{"role": "user", "content": [{"text": user}]}],
                inferenceConfig={"maxTokens": 4096},
            )
            declined = r["stopReason"] in ("content_filtered", "guardrail_intervened")
            text = None if declined else "".join(c.get("text", "") for c in r["output"]["message"]["content"])
            return text, r["usage"]["inputTokens"], r["usage"]["outputTokens"]

        return ask
    if provider == "openai":
        from openai import OpenAI

        client = OpenAI(max_retries=0)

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

        # Without a timeout (in ms) it would wait for a lost reply forever.
        client = genai.Client(http_options=types.HttpOptions(timeout=TIMEOUT * 1000))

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

    client = OpenAI(base_url=base_url, api_key=os.environ.get("TEACHER_API_KEY", "EMPTY"), max_retries=0)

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


def read_item(line, out):
    """The item and the questions of a queue line. Its id goes into `out` first."""
    try:
        item = json.loads(line)
        out["id"] = item.get("id")
        if item["state"] is not None and all(options(q) for q in item["schema"].values()):
            return item, item["schema"]
    except (ValueError, AttributeError, KeyError, TypeError):
        pass
    raise Terminal("malformed item: a queue line needs an id, a state, and a schema with options")


def say(out, spend, started):
    """Print an answer line, with what it cost."""
    latency_ms = round((time.monotonic() - started) * 1000)
    out = {**out, **spend, "cost_usd": round(spend["cost_usd"], 8), "latency_ms": latency_ms}
    # A model can write half of a surrogate pair, which has no UTF-8 form.
    print(json.dumps(out, ensure_ascii=False).encode("utf-8", "replace").decode(), flush=True)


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
    parser.add_argument("--self-test", action="store_true", help="check the parsing and the error handling offline, then exit")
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
        ask = patient(logprob_provider(base_url, model))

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
        ask = patient(json_provider(provider, model))

        def call(item, questions, spend):
            problem = None
            for _ in range(max(args.retries, 0) + 1):
                text, tokens_in, tokens_out = ask(SYSTEM, user_prompt(item, questions))
                charge(spend, tokens_in, tokens_out)
                if text is None:
                    raise Terminal("the model declined to answer")
                try:
                    return parse(text, questions)
                except ValueError as e:
                    problem = e
            raise Unanswerable(f"no valid answer in {args.retries + 1} tries ({problem})")

    def label(item, questions, spend):
        """`call`, for an item that can be at fault: a provider that refuses it must answer CONTROL."""
        try:
            return call(item, questions, spend)
        except NoLine as e:
            kind, text = e.args
            if kind != "refused":
                raise
        try:
            call(CONTROL, CONTROL["schema"], spend)
        except Unanswerable:
            pass  # a bad answer is an answer
        raise Terminal(text)

    missing = in_a_row = 0
    for line in sys.stdin:
        if not line.strip():
            continue
        started = time.monotonic()
        spend = {"cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0}
        out = {"id": None}
        try:
            item, questions = read_item(line, out)
            results = [label(item, questions, spend) for _ in range(samples)]
            answer = vote(results, questions) if samples > 1 else results[0]
            out["ground_truth"] = answer["labels"]
            for field, key in (("probs", "teacher_probs"), ("confidence", "teacher_confidence"), ("rationale", "rationale")):
                if answer.get(field):
                    out[key] = answer[field]
        except Unanswerable as e:
            out[e.field] = str(e)
            warn(f"{out['id']}: {e}")
        except NoLine as e:
            kind, text = e.args
            if any(spend.values()):
                say({"id": None}, spend, started)
            if kind != "busy":
                sys.exit(
                    "teacher: stopped, because the provider refuses every request. Run the same command again "
                    f"once this is fixed: {text}"
                )
            missing, in_a_row = missing + 1, in_a_row + 1
            if in_a_row == IN_A_ROW:
                sys.exit(
                    f"teacher: stopped, because {in_a_row} items in a row got no answer. Run the same command "
                    f"again once the provider works: {text}"
                )
            warn(f"{out['id']}: no answer: {text}")
            continue
        in_a_row = 0
        say(out, spend, started)
    if missing:
        sys.exit(f"teacher: {missing} items got no answer. Run the same command again to ask for them, or take them out of the queue")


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
    # The answer among prose, other objects, and thoughts. A thought is never the answer.
    said, unsaid = ('{"labels": {"dept": "%s", "level": 1, "escalate": "yes"}}' % d for d in ("technical", "billing"))
    right = {"dept": "technical", "level": "1", "escalate": "true"}
    for reply in (
        f"By {{the rules}} it is {said}. I hope {{this}} helps.",
        f"{unsaid} No, wait: {said}",
        f'{said} {{"note": {{"dept": "billing"}}}}',
        f"<think>{unsaid}</think>{said}",
        f"<THINKING>{unsaid}</THINKING>{said}<think>{unsaid}",
        f"{unsaid}</think>{said}",  # the prompt template wrote the opening tag
        said[:-1] + ', "rationale": "<think> is a tag, } is a brace"}',
    ):
        assert parse(reply, questions)["labels"] == right, reply
    for word, key in (("Yes", "true"), ("no", "false"), (1, "true"), ("0", "false"), (False, "false")):
        assert parse(json.dumps({"labels": {"q": word}}), {"q": {"type": "noul"}})["labels"] == {"q": key}, word
    for bad in (
        "no json here",
        '{"labels": {"dept": "sales", "level": 0, "escalate": false}}',
        '{"labels": {"dept": "billing", "level": "yes", "escalate": false}}',
        "<think>" + said,
        said + "</think>",
        said[:-1],
        '{"labels": ["billing"]}',
        '{"labels": {"dept": ' + "[" * 5000 + "]" * 5000 + "}}",
    ):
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
    # lemmata reuses the answers that v0.1.5 journaled, since it asked with this very prompt. Change
    # the prompt, and that rule in label.rs (`same_teacher`) must go.
    import hashlib

    prompt = SYSTEM + user_prompt({"state": {"text": "refund"}}, questions)
    assert hashlib.sha256(prompt.encode()).hexdigest()[:16] == "763899b09d03e1d8", "the prompt changed"

    # main(), with a provider that plays a script (each request gets a reply or an error) and a clock
    # that does not wait. Every reply is 1000 tokens in and 100 out, at $1 and $5 per million.
    from types import SimpleNamespace

    class Refusal(Exception):
        def __init__(self, status, message="", after=None, code=None):
            super().__init__(message)
            self.status_code, self.code = status, code
            self.response = SimpleNamespace(headers={"retry-after": after} if after else {})

    class Boto(Exception):
        response = {"ResponseMetadata": {"HTTPStatusCode": 429, "HTTPHeaders": {"retry-after": "9"}}}

    class Genai(Exception):
        code = 503

    def play(script, queue):
        now, waits, asked, exit_message = [1.8e9], [], [], None

        def ask(system, user):
            asked.append(user)
            step = script[len(asked) - 1] if len(asked) <= len(script) else Refusal(401, "not in the script")
            if isinstance(step, Exception):
                raise step
            return step, 1000, 100

        def sleep(seconds):
            waits.append(round(seconds))
            now[0] += seconds

        saved = json_provider, time.sleep, time.time, sys.argv, sys.stdin, sys.stdout
        globals()["json_provider"], time.sleep, time.time = lambda provider, model: ask, sleep, lambda: now[0]
        sys.argv = ["teacher.py", "--teacher", "anthropic:claude-haiku-4-5", "--require-price"]
        sys.stdin, sys.stdout = io.StringIO("\n".join(queue)), io.StringIO()
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                main()
        except SystemExit as e:
            exit_message = str(e)
        finally:
            printed = sys.stdout.getvalue()
            globals()["json_provider"], time.sleep, time.time, sys.argv, sys.stdin, sys.stdout = saved
        printed.encode()  # as stdout does it: half a surrogate pair would stop here
        lines = []
        for line in map(json.loads, printed.splitlines()):
            kind = next((k for k in ("ground_truth", "error", "terminal_error") if k in line), None)
            assert line.get("ground_truth", right) == right, line
            lines.append((line["id"], kind, round(line["cost_usd"] / 0.0015, 6)))
        return len(asked), waits, lines, exit_message

    items = [json.dumps({"id": f"t{i}", "state": "refund", "schema": questions}) for i in range(1, 10)]
    malformed = [json.dumps({"id": "t0", "state": None, "schema": questions}), '{"id": "t0"}']
    later, date = "3600", email.utils.formatdate(1.8e9 + 30, usegmt=True)
    half = said[:-1] + ', "rationale": "\\ud83d"}'
    good = lambda i: (f"t{i}", "ground_truth", 1)
    # The script, how many of the items, the waits, the lines as (id, kind, paid replies), the exit message.
    for script, n, waits, lines, message in (
        ([said, half], 2, [], [good(1), good(2)], None),
        ([None, said], 2, [], [("t1", "terminal_error", 1), good(2)], None),
        (["no", "{", "?", said], 2, [], [("t1", "error", 3), good(2)], None),
        # Another try can work: the waits double, or follow a longer Retry-After.
        ([Refusal(429, after="7"), Refusal(529), Refusal(500, after="1"), said], 1, [7, 4, 8], [good(1)], None),
        ([Refusal(503, after=date), Boto(), Genai(), said], 1, [30, 9, 8], [good(1)], None),
        ([TimeoutError(), ConnectionResetError(), said], 1, [2, 4], [good(1)], None),
        # The tries or the patience run out: no line, so a rerun asks again. The other items go on.
        ([Refusal(500)] * TRIES + [said], 2, [2, 4, 8, 16, 32], [good(2)], "1 items got no answer"),
        ([Refusal(429, after=later)] * 4 + [said, Refusal(429, after=later), said], 7, [], [good(5), good(7)], "5 items got no answer"),
        ([Refusal(429, after=later)] * IN_A_ROW, 9, [], [], "5 items in a row"),
        # A refused item is at fault if CONTROL is answered, and otherwise the setup is.
        ([Refusal(400, "prompt is too long"), said, said, said, said], 2, [], [("t1", "terminal_error", 3), good(2)], None),
        ([Refusal(429, "Request too large for gpt"), None, said], 2, [], [("t1", "terminal_error", 1), good(2)], None),
        ([KeyError("choices"), None, said], 2, [], [("t1", "terminal_error", 1), good(2)], None),
        ([Refusal(400, "too long"), Refusal(400, "credit balance is too low")], 2, [], [], "credit balance is too low"),
        ([Refusal(403), Refusal(403, "no access")], 2, [], [], "no access"),
        # These stop the run at once. What an item cost before that is told without its id.
        ([Refusal(401, "bad key")], 2, [], [], "bad key"),
        ([Refusal(429, "no quota", code="insufficient_quota")], 2, [], [], "no quota"),
        ([said, "no", Refusal(404, "no such model")], 2, [], [good(1), (None, None, 1)], "no such model"),
    ):
        got = play(script, items[:n])
        assert got[:3] == (len(script), waits, lines) and (message or "None") in str(got[3]), (script, got)
    got = play([said], [*malformed, "not json", *items[:1]])
    assert got[2:] == ([("t0", "terminal_error", 0)] * 2 + [(None, "terminal_error", 0), good(1)], None), got
    print("teacher.py self-test passed")


if __name__ == "__main__":
    main()
