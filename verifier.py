#!/usr/bin/env python3
"""Portable first-token verifier for local OpenAI-compatible inference servers.

Fixed 32 canaries (retrieval, code, tool JSON, strict JSON, reasoning,
instruction). Baseline mode records the first-token logprob top-k distribution
(with a residual bucket for the unseen tail) per canary and persists it bound
to model, model revision and tokenizer. Compare mode replays the same canaries
against a second loopback endpoint and gates on answer quality plus
distribution divergence. Missing evidence (no logprobs, no top-k, incomplete
baseline, binding mismatch) always fails; there is no opt-out.

Standard library only. Endpoints must be loopback HTTP(S) URLs or bare ports;
no cloud endpoint is ever contacted. CLI:

  python3 verifier.py canaries
  python3 verifier.py baseline --endpoint 8080 --model M \\
      --model-revision R --tokenizer T --out baseline.json
  python3 verifier.py compare --endpoint 8081 --model M \\
      --model-revision R --tokenizer T --baseline baseline.json
Exit codes: 0 pass (or baseline saved), 1 verdict fail / incomplete evidence,
2 usage, endpoint, schema or I/O errors.
"""
import argparse
import dataclasses
import hashlib
import http.client
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SCHEMA = "inference-lab/verifier-baseline"
SCHEMA_VERSION = 1
TOP_K = 20
RESIDUAL_KEY = "\x00residual"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
DEFAULT_TIMEOUT = 30.0


class IncompleteEvidenceError(ValueError):
    """Required logprob / baseline evidence is missing or invalid."""


class BaselineError(ValueError):
    """Persisted baseline is malformed or unbound."""


class EndpointError(ValueError):
    """Endpoint is not a loopback URL or port."""


@dataclasses.dataclass(frozen=True)
class Thresholds:
    """Explicit quality gates. Rates in [0, 1]; TV distances in [0, 2]."""

    min_pass_rate: float = 0.90
    min_category_pass_rate: float = 0.80
    max_mean_tv: float = 0.10
    max_tv: float = 0.30
    min_top1_agreement: float = 0.90

    def __post_init__(self):
        for name in ("min_pass_rate", "min_category_pass_rate", "min_top1_agreement"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or not 0.0 <= v <= 1.0:
                raise ValueError("%s must be a finite rate in [0, 1], got %r" % (name, v))
        for name in ("max_mean_tv", "max_tv"):
            v = getattr(self, name)
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or not 0.0 <= v <= 2.0:
                raise ValueError("%s must be a finite distance in [0, 2], got %r" % (name, v))


def _canary(cid, category, prompt, expect, max_tokens=48):
    return {"id": cid, "category": category,
            "messages": [{"role": "user", "content": prompt}],
            "expect": expect, "max_tokens": max_tokens}


# Fixed canary set. Prompts pin the required output shape so grading is
# deterministic; answers are synthetic and public.
CANARIES = [
    _canary("canary-01", "retrieval",
            "Passage: The archive box is labelled K-418 and sits on shelf 3. "
            "Question: What is the archive box label? Reply with only the label.",
            {"kind": "exact", "text": "K-418"}),
    _canary("canary-02", "retrieval",
            "Records: Ana Ruiz booked the north studio. Ben Osei booked the east studio. "
            "Mara Lindqvist booked the south studio. Question: Who booked the south studio? "
            "Reply with only the full name.",
            {"kind": "exact", "text": "Mara Lindqvist"}),
    _canary("canary-03", "retrieval",
            "The launch code word is LANTERN-7 and it rotates every Monday. "
            "Question: What is the launch code word? Reply with only the code word.",
            {"kind": "exact", "text": "LANTERN-7"}),
    _canary("canary-04", "retrieval",
            "Notice: the harbour tour moves to 14 March if the storm continues. "
            "Question: If the storm continues, to which date does the harbour tour move? "
            "Reply with only the date.",
            {"kind": "exact", "text": "14 March"}),
    _canary("canary-05", "retrieval",
            "The warehouse holds 27 crates of rivets and 9 crates of bolts. "
            "Question: How many crates of rivets are there? Reply with only the number.",
            {"kind": "exact", "text": "27"}),
    _canary("canary-06", "retrieval",
            "The dental clinic at Harbour Road opens at 08:30 on weekdays. "
            "Question: On which road is the dental clinic? Reply with only the road name.",
            {"kind": "exact", "text": "Harbour Road"}),
    _canary("canary-07", "retrieval",
            "The blue folder contains the signed contract. The red folder contains receipts. "
            "Question: Which folder, by colour only, contains the signed contract? "
            "Reply with only the colour in lowercase.",
            {"kind": "exact", "text": "blue"}),
    _canary("canary-08", "retrieval",
            "Queue order: Tomas, Priya, Jonas, Wren. "
            "Question: Who is third in the queue? Reply with only the first name.",
            {"kind": "exact", "text": "Jonas"}),
    _canary("canary-09", "code",
            "Write Python code only. Define a function add(a, b) that returns a + b.",
            {"kind": "contains", "all": ["def add(a, b):"], "any": ["return a + b", "return a+b"]}, 160),
    _canary("canary-10", "code",
            "Write Python code only. Use 'for i in range(5):' and print(i) on each iteration "
            "so the numbers 0 to 4 are printed, one per line.",
            {"kind": "contains", "all": ["range(5)", "print(i)"], "any": ["for i in range(5)"]}, 160),
    _canary("canary-11", "code",
            "Write Python code only. Given a JSON string variable s, parse it with json.loads(s) "
            "and assign the result to data.",
            {"kind": "contains", "all": ["import json", "json.loads(s)"], "any": ["data = json.loads(s)", "data=json.loads(s)"]}, 160),
    _canary("canary-12", "code",
            "Write Python code only. Define a function square(x) that returns x squared.",
            {"kind": "contains", "all": ["def square(x):"], "any": ["return x * x", "return x*x", "return x ** 2", "return x**2"]}, 160),
    _canary("canary-13", "code",
            "Write Python code only. Convert string s to an int inside a try block, "
            "with an except ValueError handler that sets the result to 0.",
            {"kind": "contains", "all": ["try:", "int(s)", "except ValueError"], "any": ["result = 0", "result=0"]}, 160),
    _canary("canary-14", "code",
            "Write Python code only. Define a function smallest(items) that returns the "
            "smallest item by returning sorted(items)[0].",
            {"kind": "contains", "all": ["def smallest(items):", "sorted(items)[0]"], "any": ["return sorted(items)[0]", "return sorted(items) [0]"]}, 160),
    _canary("canary-15", "tool",
            'Reply with only a JSON object of the form {"tool": "get_weather", "arguments": {"city": "Amersfoort"}} '
            "using tool get_weather for the city Amersfoort. No prose, no markdown fences.",
            {"kind": "tool", "tool": "get_weather", "arguments": {"city": "Amersfoort"}}, 96),
    _canary("canary-16", "tool",
            'Reply with only a JSON object of the form {"tool": "set_timer", "arguments": {"minutes": 15}} '
            "using tool set_timer for 15 minutes. No prose, no markdown fences.",
            {"kind": "tool", "tool": "set_timer", "arguments": {"minutes": 15}}, 96),
    _canary("canary-17", "tool",
            'Reply with only a JSON object of the form {"tool": "book_room", "arguments": {"room": "north studio", "day": "Tuesday"}} '
            "using tool book_room for room north studio on Tuesday. No prose, no markdown fences.",
            {"kind": "tool", "tool": "book_room", "arguments": {"room": "north studio", "day": "Tuesday"}}, 96),
    _canary("canary-18", "tool",
            'Reply with only a JSON object of the form {"tool": "search_web", "arguments": {"query": "tide times Rotterdam"}} '
            "using tool search_web with query tide times Rotterdam. No prose, no markdown fences.",
            {"kind": "tool", "tool": "search_web", "arguments": {"query": "tide times Rotterdam"}}, 96),
    _canary("canary-19", "tool",
            'Reply with only a JSON object of the form {"tool": "convert_units", "arguments": {"value": 72, "from": "F", "to": "C"}} '
            "using tool convert_units to convert 72 from F to C. No prose, no markdown fences.",
            {"kind": "tool", "tool": "convert_units", "arguments": {"value": 72, "from": "F", "to": "C"}}, 96),
    _canary("canary-20", "tool",
            'Reply with only a JSON object of the form {"tool": "create_alarm", "arguments": {"time": "07:30", "label": "gym"}} '
            "using tool create_alarm at 07:30 with label gym. No prose, no markdown fences.",
            {"kind": "tool", "tool": "create_alarm", "arguments": {"time": "07:30", "label": "gym"}}, 96),
    _canary("canary-21", "json",
            'Reply with only JSON, no markdown fences: an object with keys "capital" and "currency" '
            "giving the capital of Norway and the three-letter uppercase ISO 4217 currency code for Norway.",
            {"kind": "json", "value": {"capital": "Oslo", "currency": "NOK"}}, 96),
    _canary("canary-22", "json",
            "Reply with only JSON, no markdown fences: an array of the first three prime numbers.",
            {"kind": "json", "value": [2, 3, 5]}, 96),
    _canary("canary-23", "json",
            "Extract these facts and reply with only JSON, no markdown fences: "
            "Katherine is 34 years old and lives in Utrecht. "
            'Use keys "name", "age" and "city".',
            {"kind": "json", "value": {"name": "Katherine", "age": 34, "city": "Utrecht"}}, 96),
    _canary("canary-24", "json",
            "Reply with only JSON, no markdown fences: an object confirming a completed check "
            'of 3 items, with keys "ok" (true) and "count" (3).',
            {"kind": "json", "value": {"ok": True, "count": 3}}, 96),
    _canary("canary-25", "reasoning",
            "What is 17 * 6 + 8? Reply with only the number.",
            {"kind": "exact", "text": "110"}),
    _canary("canary-26", "reasoning",
            "What is the next number in the sequence 3, 7, 11, 15? Reply with only the number.",
            {"kind": "exact", "text": "19"}),
    _canary("canary-27", "reasoning",
            "All cats are mammals. Some pets are cats. Question: does it follow that all pets "
            "are mammals? Reply with only yes or no.",
            {"kind": "exact", "text": "no"}),
    _canary("canary-28", "reasoning",
            "A train travels at 60 km/h for 2.5 hours. How many kilometres does it cover? "
            "Reply with only the number.",
            {"kind": "exact", "text": "150"}),
    _canary("canary-29", "instruction",
            "Reply with only the word READY, in uppercase, and nothing else.",
            {"kind": "exact", "text": "READY"}),
    _canary("canary-30", "instruction",
            "Reply with exactly these three words and nothing else: bright silver moon",
            {"kind": "exact", "text": "bright silver moon"}),
    _canary("canary-31", "instruction",
            "Reply with only the word open, without any punctuation or other words.",
            {"kind": "exact", "text": "open"}),
    _canary("canary-32", "instruction",
            "Reply with only the colour of a clear daytime sky, as one lowercase word.",
            {"kind": "exact", "text": "blue"}),
]


def canary_set_hash(canaries=CANARIES):
    """SHA-256 of the canonical canary definitions; binds a baseline to this set."""
    canon = json.dumps(canaries, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def parse_endpoint(value):
    """Return a normalized loopback chat-completions URL or raise EndpointError.

    Accepts a bare port (int or digits), or an http/https URL whose host is
    exactly 127.0.0.1, localhost or ::1, with no userinfo, query or fragment.
    A path ending in /v1/chat/completions is kept; /v1 gets /chat/completions
    appended; any other path gets /v1/chat/completions appended.
    """
    if isinstance(value, bool):
        raise EndpointError("invalid endpoint %r" % (value,))
    if isinstance(value, int) or (isinstance(value, str) and value.strip().isdigit()):
        port = int(value)
        if not 1 <= port <= 65535:
            raise EndpointError("port out of range: %d" % port)
        return "http://127.0.0.1:%d/v1/chat/completions" % port
    if not isinstance(value, str) or not value.strip():
        raise EndpointError("invalid endpoint %r" % (value,))
    parts = urllib.parse.urlsplit(value.strip())
    if parts.scheme not in ("http", "https"):
        raise EndpointError("endpoint scheme must be http or https: %r" % value)
    if parts.username or parts.password:
        raise EndpointError("endpoint must not carry userinfo: %r" % value)
    if parts.query or parts.fragment:
        raise EndpointError("endpoint must not carry query or fragment: %r" % value)
    host = (parts.hostname or "").lower()
    if host not in LOOPBACK_HOSTS:
        raise EndpointError("endpoint host is not loopback: %r" % (host or value,))
    try:
        port = parts.port
    except ValueError:
        raise EndpointError("endpoint port is invalid: %r" % value)
    if port is not None and not 1 <= port <= 65535:
        raise EndpointError("endpoint port out of range: %r" % value)
    netloc = "[::1]" if host == "::1" else host
    if port is not None:
        netloc += ":%d" % port
    path = parts.path.rstrip("/")
    if path.endswith("/v1/chat/completions"):
        full = path
    elif path.endswith("/v1"):
        full = path + "/chat/completions"
    elif path:
        full = path + "/v1/chat/completions"
    else:
        full = "/v1/chat/completions"
    return "%s://%s%s" % (parts.scheme, netloc, full)


def make_transport(endpoint, timeout=DEFAULT_TIMEOUT, api_key=None):
    """Return send(body) -> response dict POSTing to a validated loopback URL."""
    url = parse_endpoint(endpoint)
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number")

    def send(body):
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key:
            headers["Authorization"] = "Bearer " + str(api_key)
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with opener.open(req, timeout=timeout) as res:
                raw = res.read(4 * 1024 * 1024)
        except urllib.error.HTTPError as exc:
            raise OSError("endpoint returned HTTP %d" % exc.code) from exc
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError) as exc:
            raise OSError("loopback request failed: %s" % exc) from exc
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise OSError("endpoint did not return JSON") from exc
        if not isinstance(parsed, dict):
            raise OSError("endpoint did not return a JSON object")
        return parsed

    return send


def prob_from_logprob(logprob):
    if not isinstance(logprob, (int, float)) or isinstance(logprob, bool) or not math.isfinite(logprob):
        raise IncompleteEvidenceError("logprob is not a finite number: %r" % (logprob,))
    if logprob > 0:
        raise IncompleteEvidenceError("logprob above zero is invalid evidence: %r" % (logprob,))
    return math.exp(logprob)


def distribution_from_topk(entries):
    """Build (token -> prob, residual_prob, residual_logprob) from top-k entries.

    Duplicate tokens keep their largest logprob. The residual bucket holds
    1 - sum(probs) for tokens the server did not return; its logprob is None
    when the residual is exactly zero.
    """
    if not isinstance(entries, (list, tuple)) or not entries:
        raise IncompleteEvidenceError("first-token top-k evidence is missing")
    best = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("token"), str):
            raise IncompleteEvidenceError("top-k entry is missing its token")
        token = entry["token"]
        lp = entry.get("logprob")
        prob = prob_from_logprob(lp)
        if token not in best or lp > best[token][0]:
            best[token] = (lp, prob)
    dist = {tok: prob for tok, (lp, prob) in best.items()}
    total = math.fsum(dist.values())
    if total > 1.0 + 1e-9:
        raise IncompleteEvidenceError("top-k probabilities sum above 1: %r" % (total,))
    residual = 1.0 - total
    if residual < 0.0:
        residual = 0.0
    residual_logprob = math.log(residual) if residual > 0.0 else None
    return dist, residual, residual_logprob


def tv_distance(dist_a, residual_a, dist_b, residual_b):
    """Total variation distance over the union of tokens plus residual buckets."""
    keys = set(dist_a) | set(dist_b)
    total = math.fsum(abs(dist_a.get(k, 0.0) - dist_b.get(k, 0.0)) for k in keys)
    total += abs(residual_a - residual_b)
    return 0.5 * total


def _norm_ws(text):
    return re.sub(r"\s+", " ", text or "").strip()


def _strip_fences(text):
    t = (text or "").strip()
    if t.startswith("```"):
        lines = t.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


def _message_text(message):
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            elif isinstance(part, str):
                parts.append(part)
        return "".join(parts)
    return ""


def _native_tool_calls(message):
    calls = message.get("tool_calls") if isinstance(message, dict) else None
    if not isinstance(calls, list):
        return []
    out = []
    for call in calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = fn.get("name") or call.get("name")
        args = fn.get("arguments", call.get("arguments"))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = None
        out.append({"name": name, "arguments": args})
    return out


def grade(canary, text, tool_calls=None):
    """Grade one answer against the canary expectation. Malformed input fails."""
    expect = canary["expect"]
    kind = expect.get("kind")
    try:
        if kind == "tool":
            for call in (tool_calls or []):
                if call.get("name") == expect["tool"] and call.get("arguments") == expect["arguments"]:
                    return True
            if tool_calls:
                return False
            parsed = json.loads(_strip_fences(text))
            if not isinstance(parsed, dict):
                return False
            name = parsed.get("tool") or parsed.get("name")
            return name == expect["tool"] and parsed.get("arguments") == expect["arguments"]
        if kind == "json":
            return json.loads(_strip_fences(text)) == expect["value"]
        if kind == "exact":
            return _norm_ws(text) == _norm_ws(expect["text"])
        if kind == "contains":
            hay = _norm_ws(text).casefold()
            if any(_norm_ws(n).casefold() not in hay for n in expect.get("all", [])):
                return False
            anys = expect.get("any", [])
            return not anys or any(_norm_ws(n).casefold() in hay for n in anys)
    except (ValueError, TypeError, KeyError):
        return False
    return False


def _extract_first_token(choice):
    """Return (first_token, first_logprob, topk, dist, residual, residual_lp).

    Raises IncompleteEvidenceError on any missing or invalid logprob evidence.
    """
    logprobs = choice.get("logprobs") if isinstance(choice, dict) else None
    content = logprobs.get("content") if isinstance(logprobs, dict) else None
    if not isinstance(content, list) or not content or not isinstance(content[0], dict):
        raise IncompleteEvidenceError("first-token logprobs are missing")
    first = content[0]
    token = first.get("token")
    lp = first.get("logprob")
    if not isinstance(token, str):
        raise IncompleteEvidenceError("first token is missing")
    prob_from_logprob(lp)
    entries = first.get("top_logprobs")
    dist, residual, residual_lp = distribution_from_topk(entries)
    # Build topk from the deduped distribution so duplicate tokens cannot appear.
    seen = {}
    for e in entries:
        if e["token"] not in seen or e["logprob"] > seen[e["token"]]:
            seen[e["token"]] = e["logprob"]
    topk = [{"token": tok, "logprob": seen[tok], "prob": dist[tok]}
            for tok in sorted(seen, key=lambda t: -seen[t])]
    return token, lp, topk, dist, residual, residual_lp


def run_canaries(model, send, canaries=CANARIES, top_k=TOP_K):
    """Run every canary through send(body) -> response dict; collect all evidence.

    Transport errors and missing logprobs are recorded per canary, never
    raised, so one bad answer cannot hide the rest of the run. Every result
    carries evidence_complete; anything incomplete must fail downstream.
    """
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    if not 1 <= int(top_k) <= 20:
        raise ValueError("top_k must be between 1 and 20")
    results = []
    for canary in canaries:
        row = {"id": canary["id"], "category": canary["category"], "passed": False,
               "answer_text": "", "answer_hash": hashlib.sha256(b"").hexdigest(),
               "first_token": None, "first_logprob": None, "topk": [],
               "topk_requested": int(top_k), "topk_returned": 0,
               "residual_prob": None, "residual_logprob": None,
               "error": None, "evidence_complete": False}
        body = {"model": model, "messages": canary["messages"], "temperature": 0,
                "stream": False, "max_tokens": canary["max_tokens"],
                "logprobs": True, "top_logprobs": int(top_k)}
        try:
            response = send(body)
        except Exception as exc:  # transport failure is evidence, recorded not hidden
            row["error"] = "%s: %s" % (type(exc).__name__, exc)
            results.append(row)
            continue
        try:
            choices = response.get("choices") if isinstance(response, dict) else None
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise IncompleteEvidenceError("response has no choices")
            choice = choices[0]
            message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            text = _message_text(message)
            token, lp, topk, _dist, residual, residual_lp = _extract_first_token(choice)
        except IncompleteEvidenceError as exc:
            row["error"] = str(exc)
            # Still grade any answer text we can recover for diagnostics.
            try:
                text = _message_text(response["choices"][0].get("message") or {})
                row["passed"] = grade(canary, text, _native_tool_calls(response["choices"][0].get("message") or {}))
                row["answer_text"] = text[:2000]
                row["answer_hash"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
            except Exception:
                pass
            results.append(row)
            continue
        row.update(passed=grade(canary, text, _native_tool_calls(message)),
                   answer_text=text[:2000],
                   answer_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                   first_token=token, first_logprob=lp, topk=topk,
                   topk_returned=len(topk), residual_prob=residual,
                   residual_logprob=residual_lp, evidence_complete=True)
        results.append(row)
    return results


def run_endpoint(endpoint, model, timeout=DEFAULT_TIMEOUT, api_key=None, canaries=CANARIES, top_k=TOP_K):
    """Validate the loopback endpoint, then run all canaries against it."""
    return run_canaries(model, make_transport(endpoint, timeout=timeout, api_key=api_key),
                        canaries=canaries, top_k=top_k)


def _require_binding(model, model_revision, tokenizer):
    for name, value in (("model", model), ("model_revision", model_revision), ("tokenizer", tokenizer)):
        if not isinstance(value, str) or not value.strip():
            raise BaselineError("baseline binding field %s is missing or empty" % name)


def _validate_evidence_row(row, where):
    if not isinstance(row, dict):
        raise BaselineError("%s: result is not an object" % where)
    for field in ("id", "category", "passed", "first_token", "first_logprob",
                  "topk", "topk_returned", "residual_prob", "evidence_complete"):
        if field not in row:
            raise BaselineError("%s: missing evidence field %s" % (where, field))
    if row.get("evidence_complete") is not True:
        raise IncompleteEvidenceError("%s: evidence_complete is not true" % where)
    if not isinstance(row.get("first_token"), str):
        raise IncompleteEvidenceError("%s: first_token evidence is missing" % where)
    prob_from_logprob(row.get("first_logprob"))
    topk = row.get("topk")
    if not isinstance(topk, list) or not topk:
        raise IncompleteEvidenceError("%s: top-k evidence is missing" % where)
    dist, residual, _rlp = distribution_from_topk(
        [{"token": e.get("token"), "logprob": e.get("logprob")} if isinstance(e, dict) else None for e in topk])
    rp = row.get("residual_prob")
    if not isinstance(rp, (int, float)) or isinstance(rp, bool) or not math.isfinite(rp) or not 0.0 <= rp <= 1.0:
        raise IncompleteEvidenceError("%s: residual_prob evidence is invalid" % where)
    if abs(rp - residual) > 1e-9:
        raise IncompleteEvidenceError("%s: residual_prob does not match top-k evidence" % where)
    if row.get("topk_returned") != len(dist):
        raise IncompleteEvidenceError("%s: topk_returned does not match top-k evidence" % where)


def make_baseline(results, model, model_revision, tokenizer, thresholds=None, canaries=CANARIES):
    """Validate complete run evidence and return the persistable baseline dict."""
    _require_binding(model, model_revision, tokenizer)
    if thresholds is None:
        thresholds = Thresholds()
    ids = [c["id"] for c in canaries]
    by_id = {}
    for row in results or []:
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            by_id[row["id"]] = row
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise IncompleteEvidenceError("missing canary evidence: %s" % ",".join(missing))
    extra = sorted(set(by_id) - set(ids))
    if extra:
        raise IncompleteEvidenceError("unknown canary evidence: %s" % ",".join(extra))
    ordered = []
    for cid in ids:
        row = dict(by_id[cid])
        _validate_evidence_row(row, cid)
        ordered.append(row)
    return {"schema": SCHEMA, "version": SCHEMA_VERSION, "model": model,
            "model_revision": model_revision, "tokenizer": tokenizer,
            "canary_hash": canary_set_hash(canaries),
            "top_k": TOP_K, "thresholds": dataclasses.asdict(thresholds),
            "created_at": int(time.time()), "results": ordered}


def save_baseline(path, baseline, overwrite=False):
    """Persist a validated baseline. Refuses to overwrite unless asked."""
    if not isinstance(baseline, dict):
        raise BaselineError("baseline is not a JSON object")
    _require_binding(baseline.get("model"), baseline.get("model_revision"), baseline.get("tokenizer"))
    if baseline.get("schema") != SCHEMA or baseline.get("version") != SCHEMA_VERSION:
        raise BaselineError("baseline schema or version is not supported")
    for row in baseline.get("results") or []:
        _validate_evidence_row(row, str(row.get("id", "?")))
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError("baseline already exists (use overwrite to replace): %s" % path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(baseline, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_baseline(path):
    """Load and fully validate a persisted baseline; any gap raises."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (ValueError, UnicodeDecodeError) as exc:
        raise BaselineError("baseline is not valid JSON: %s" % exc) from exc
    if not isinstance(data, dict):
        raise BaselineError("baseline is not a JSON object")
    if data.get("schema") != SCHEMA or data.get("version") != SCHEMA_VERSION:
        raise BaselineError("baseline schema or version is not supported")
    _require_binding(data.get("model"), data.get("model_revision"), data.get("tokenizer"))
    if not isinstance(data.get("canary_hash"), str) or not data["canary_hash"]:
        raise BaselineError("baseline canary_hash is missing")
    results = data.get("results")
    if not isinstance(results, list) or len(results) != len(CANARIES):
        raise BaselineError("baseline must contain exactly %d canary results" % len(CANARIES))
    ids = [c["id"] for c in CANARIES]
    seen = []
    for row in results:
        _validate_evidence_row(row, str(row.get("id", "?")) if isinstance(row, dict) else "?")
        seen.append(row["id"])
    if sorted(seen) != sorted(ids):
        raise BaselineError("baseline canary ids do not match the fixed canary set")
    return data


def shared_kl(reference, candidate):
    """KL in nats on the common top-k partition. All other tokens form one bin."""
    common = sorted(reference.keys() & candidate.keys())
    if not common:
        raise ValueError("disjoint top-k supports")
    a,b = ([dist[k] for k in common] for dist in (reference,candidate))
    a.append(max(0.0,1.0-math.fsum(a)))
    b.append(max(0.0,1.0-math.fsum(b)))
    if any(x>0 and y<=0 for x,y in zip(a,b)):
        raise ValueError("zero probability for a reference bin")
    return max(0.0,math.fsum(x*math.log(x/y) for x,y in zip(a,b) if x>0))


def _dist_of(row):
    dist = {}
    for e in row.get("topk") or []:
        dist[e["token"]] = e["prob"] if isinstance(e.get("prob"), (int, float)) else math.exp(e["logprob"])
    return dist, row.get("residual_prob")


def compare(baseline, candidate_results, model, model_revision, tokenizer,
            thresholds=None, canaries=CANARIES):
    """Gate candidate results against a persisted baseline. Never passes on gaps."""
    if thresholds is None:
        thresholds = Thresholds()
    reasons = []
    binding_ok = True
    for field, want in (("model", model), ("model_revision", model_revision), ("tokenizer", tokenizer)):
        got = baseline.get(field) if isinstance(baseline, dict) else None
        if not isinstance(want, str) or not want.strip():
            reasons.append("binding_missing:%s" % field)
            binding_ok = False
        elif got != want:
            reasons.append("binding_mismatch:%s" % field)
            binding_ok = False
    current_hash = canary_set_hash(canaries)
    if not isinstance(baseline, dict) or baseline.get("canary_hash") != current_hash:
        reasons.append("binding_mismatch:canary_hash")
        binding_ok = False
    base_by_id = {}
    for row in (baseline.get("results") or []) if isinstance(baseline, dict) else []:
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            base_by_id[row["id"]] = row
    cand_by_id = {}
    for row in candidate_results or []:
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            cand_by_id[row["id"]] = row
    rows = []
    tvs = []
    top1_hits = 0
    complete_pairs = 0
    for canary in canaries:
        cid = canary["id"]
        base = base_by_id.get(cid)
        cand = cand_by_id.get(cid)
        row = {"id": cid, "category": canary["category"],
               "baseline_passed": base.get("passed") if base else None,
               "candidate_passed": cand.get("passed") if cand else None,
               "top1_agree": None, "tv": None, "evidence_complete": False}
        if base is None or cand is None:
            reasons.append("missing_evidence:%s:%s" % (cid, "baseline" if base is None else "candidate"))
            rows.append(row)
            continue
        base_ok = base.get("evidence_complete") is True
        cand_ok = cand.get("evidence_complete") is True
        if not base_ok:
            reasons.append("missing_evidence:%s:baseline" % cid)
        if not cand_ok:
            reasons.append("missing_evidence:%s:candidate" % cid)
        if base_ok and cand_ok:
            try:
                bdist, bres = _dist_of(base)
                cdist, cres = _dist_of(cand)
                tv = tv_distance(bdist, bres, cdist, cres)
                row["shared_kl_nats"] = shared_kl(bdist, cdist)
            except Exception as exc:
                row["evidence_error"] = str(exc)[:160]
                reasons.append("missing_evidence:%s:invalid" % cid)
                rows.append(row)
                continue
            row.update(top1_agree=base.get("first_token") == cand.get("first_token"),
                       tv=tv, evidence_complete=True)
            tvs.append(tv)
            complete_pairs += 1
            if row["top1_agree"]:
                top1_hits += 1
        rows.append(row)
    def rate(rows_, key):
        # Denominator is every canary in scope: a missing row counts as a fail.
        if not rows_:
            return 0.0
        return sum(1 for r in rows_ if r.get(key) is True) / len(rows_)
    cand_rows = [r for r in rows]
    pass_rate = rate(cand_rows, "candidate_passed")
    base_pass_rate = rate(cand_rows, "baseline_passed")
    per_category = {}
    for cat in sorted({c["category"] for c in canaries}):
        sub = [r for r in rows if r["category"] == cat]
        per_category[cat] = rate(sub, "candidate_passed")
    mean_tv = math.fsum(tvs) / len(tvs) if tvs else None
    max_tv = max(tvs) if tvs else None
    top1_rate = (top1_hits / complete_pairs) if complete_pairs else 0.0
    if pass_rate < thresholds.min_pass_rate:
        reasons.append("below_threshold:min_pass_rate")
    for cat, value in per_category.items():
        if value < thresholds.min_category_pass_rate:
            reasons.append("below_threshold:min_category_pass_rate:%s" % cat)
    if complete_pairs != len(canaries):
        reasons.append("below_threshold:complete_pairs")
    elif mean_tv is not None and mean_tv > thresholds.max_mean_tv:
        reasons.append("below_threshold:max_mean_tv")
    if max_tv is not None and max_tv > thresholds.max_tv:
        reasons.append("below_threshold:max_tv")
    if complete_pairs == len(canaries) and top1_rate < thresholds.min_top1_agreement:
        reasons.append("below_threshold:min_top1_agreement")
    kl = [r["shared_kl_nats"] for r in rows if "shared_kl_nats" in r]
    metrics = {"mean_shared_kl_nats": math.fsum(kl)/len(kl) if len(kl)==len(canaries) else None, "candidate_pass_rate": pass_rate, "baseline_pass_rate": base_pass_rate,
               "per_category_pass_rate": per_category, "complete_pairs": complete_pairs,
               "mean_tv": mean_tv, "max_tv": max_tv, "top1_agreement": top1_rate}
    return {"verdict": "pass" if not reasons else "fail", "reasons": reasons,
            "binding_ok": binding_ok,
            "model": model, "model_revision": model_revision, "tokenizer": tokenizer,
            "canary_hash": current_hash, "thresholds": dataclasses.asdict(thresholds),
            "metrics": metrics, "canaries": rows}


def _add_run_args(p):
    p.add_argument("--endpoint", required=True,
                   help="loopback URL (http://127.0.0.1:PORT[/v1]) or bare port")
    p.add_argument("--model", required=True, help="exact model alias the server accepts")
    p.add_argument("--model-revision", required=True, help="pinned model revision this run is bound to")
    p.add_argument("--tokenizer", required=True, help="tokenizer identifier this run is bound to")
    p.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    p.add_argument("--api-key", default=None, help="optional bearer key for the local server")


def _add_threshold_args(p):
    d = Thresholds()
    p.add_argument("--min-pass-rate", type=float, default=d.min_pass_rate)
    p.add_argument("--min-category-pass-rate", type=float, default=d.min_category_pass_rate)
    p.add_argument("--max-mean-tv", type=float, default=d.max_mean_tv)
    p.add_argument("--max-tv", type=float, default=d.max_tv)
    p.add_argument("--min-top1-agreement", type=float, default=d.min_top1_agreement)


def _thresholds_from_args(a):
    return Thresholds(min_pass_rate=a.min_pass_rate,
                      min_category_pass_rate=a.min_category_pass_rate,
                      max_mean_tv=a.max_mean_tv, max_tv=a.max_tv,
                      min_top1_agreement=a.min_top1_agreement)


def _write_report(path, payload, overwrite):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError("report already exists (use --overwrite to replace): %s" % path)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("canaries", help="list the fixed canary set; needs no endpoint")
    pb = sub.add_parser("baseline", help="record a bound baseline from a loopback endpoint")
    _add_run_args(pb)
    _add_threshold_args(pb)
    pb.add_argument("--out", type=Path, required=True)
    pb.add_argument("--overwrite", action="store_true")
    pc = sub.add_parser("compare", help="gate a loopback endpoint against a baseline")
    _add_run_args(pc)
    _add_threshold_args(pc)
    pc.add_argument("--baseline", type=Path, required=True)
    pc.add_argument("--report", type=Path, default=None)
    pc.add_argument("--overwrite", action="store_true")
    a = parser.parse_args(argv)
    try:
        if a.action == "canaries":
            print(json.dumps({"count": len(CANARIES), "canary_hash": canary_set_hash(),
                              "canaries": CANARIES}, indent=2, ensure_ascii=False))
            return 0
        thresholds = _thresholds_from_args(a)
        send = make_transport(a.endpoint, timeout=a.timeout, api_key=a.api_key)
        baseline = load_baseline(a.baseline) if a.action == "compare" else None
        results = run_canaries(a.model, send)
        if a.action == "baseline":
            baseline = make_baseline(results, a.model, a.model_revision, a.tokenizer, thresholds)
            save_baseline(a.out, baseline, overwrite=a.overwrite)
            passed = sum(1 for r in results if r["passed"])
            print(json.dumps({"verdict": "saved", "baseline": str(a.out),
                              "model": a.model, "model_revision": a.model_revision,
                              "tokenizer": a.tokenizer, "canary_hash": baseline["canary_hash"],
                              "passed": passed, "total": len(results)}, indent=2))
            return 0
        report = compare(baseline, results, a.model, a.model_revision, a.tokenizer, thresholds)
        if a.report:
            _write_report(a.report, report, a.overwrite)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["verdict"] == "pass" else 1
    except IncompleteEvidenceError as exc:
        print(json.dumps({"verdict": "fail", "reasons": ["missing_evidence:%s" % exc]}), file=sys.stderr)
        return 1
    except (EndpointError, BaselineError, ValueError, OSError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
