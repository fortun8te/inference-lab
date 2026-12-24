#!/usr/bin/env python3
"""Engine-agnostic hill-climb benchmark for any OpenAI-compatible server (vLLM, SGLang, llama.cpp server,
TabbyAPI, MLX-LM server, LM Studio, Ollama's /v1 ...). Standard library only.

  python3 bench.py run configs/NAME.json [--long N] [--skip-cN] [--reps 6]
  python3 bench.py show [ledger.jsonl]

Config (JSON):
  {
    "name": "ctl-a",                              # unique run name (ledger key)
    "base_url": "http://127.0.0.1:8000",
    "model": "my-model",                           # served model name
    "launch": ["docker", "run", "-d", "..."],      # optional; omit to benchmark an already-running server
    "stop":   ["docker", "stop", "-t", "60", "srv"],  # optional; run after a drain wait
    "health_timeout_s": 900,
    "concurrency": 4,                              # N for the cN test
    "prefill_lengths": [4096, 32768],              # approximate prompt tokens for cold prefill
    "extra_body": {"chat_template_kwargs": {"enable_thinking": false}},  # merged into every request
    "temperature": 0.6,
    "memory": {"cap_gib": 46, "probe": ["bash", "mem.sh", "srv"], "interval_s": 3},  # probe prints bytes
    "require_ac": true                             # refuse to run on battery (Linux / macOS)
  }

Measurements (all token counts come from the server's usage stats, never from streamed chunks):
  startup_s, ttft_short_ms, c1_decode (median of --reps), c1_all, cN_aggregate (wall clock), cN_per_stream,
  prefill_<L> (prompt_tokens / TTFT on a unique cold prompt), long-context needle retrieval (--long),
  mem_peak_gib, flags (LOOP, REQ_FAIL, ON_BATTERY, MEM_CAP). Results are appended to ledger.jsonl.
The server is left running after a run (the next run's launch stops it first); stop it yourself when done.
"""
import json, math, os, random, statistics, string, subprocess, sys, threading, time, urllib.request
from verifier import parse_endpoint
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPTS = [  # fixed panel: acceptance and speed depend on content, so never randomise these
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
]
WORDS = ("river stone paper cloud engine garden silver market winter orange signal harbor violet "
         "candle forest mirror thunder copper meadow lantern").split()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class BenchmarkEvidenceError(ValueError):
    """The transport completed without enough evidence for a valid result."""


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Server:
    def __init__(self, cfg):
        self.cfg = cfg
        endpoint = parse_endpoint(cfg.get("base_url", "http://127.0.0.1:8000"))
        self.base = endpoint.removesuffix("/v1/chat/completions")
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def get(self, path, timeout=5):
        with self.opener.open(self.base + path, timeout=timeout) as r:
            return json.loads(r.read(1048576) or b"{}")

    def healthy(self):
        try:
            return any(row.get("id") == self.cfg["model"] for row in self.get("/v1/models").get("data", []))
        except Exception:
            return False

    def chat(self, prompt, max_tokens, temperature=None, timeout=None, *, require_answer=True):
        """Measure complete, usage-backed streams only; reasoning never counts as final text."""
        timeout = self.cfg.get("request_timeout_s", 300) if timeout is None else timeout
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or not 0 < timeout <= 1800:
            raise ValueError("request timeout must be in (0, 1800] seconds")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 32768:
            raise ValueError("invalid output token budget")
        extra = self.cfg.get("extra_body", {})
        if not isinstance(extra, dict) or set(extra) & {"model", "messages", "max_tokens", "max_completion_tokens", "stream", "stream_options", "temperature", "n"}:
            raise ValueError("extra_body cannot replace benchmark controls")
        body = {**extra, "model": self.cfg["model"], "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True},
                "temperature": self.cfg.get("temperature", 0.6) if temperature is None else temperature}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
        t0 = time.perf_counter(); t_first = t_answer = t_last = None
        text, reasoning = [], []; usage = {}; done = False; finish_reason = None
        with self.opener.open(req, timeout=timeout) as r:
            for raw in r:
                now = time.perf_counter()
                if now - t0 > timeout:
                    raise BenchmarkEvidenceError("stream exceeded request deadline")
                line = raw.decode("utf-8", "strict").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                ev = json.loads(data)
                if not isinstance(ev, dict) or ev.get("error"):
                    raise BenchmarkEvidenceError("stream returned an error")
                if ev.get("usage") is not None:
                    usage = ev["usage"]
                for ch in ev.get("choices") or []:
                    if ch.get("index", 0) != 0:
                        raise BenchmarkEvidenceError("unexpected additional choice")
                    d = ch.get("delta") or {}
                    final = d.get("content") or ""
                    thought = d.get("reasoning_content") or d.get("reasoning") or ""
                    if not isinstance(final, str) or not isinstance(thought, str):
                        raise BenchmarkEvidenceError("invalid streaming text")
                    if final or thought:
                        if t_first is None:
                            t_first = now
                        t_last = now
                    if final:
                        if t_answer is None:
                            t_answer = now
                        text.append(final)
                    if thought:
                        reasoning.append(thought)
                    reason = ch.get("finish_reason")
                    if reason is not None:
                        if finish_reason is not None and finish_reason != reason:
                            raise BenchmarkEvidenceError("conflicting finish reasons")
                        finish_reason = reason
        t_end = time.perf_counter()
        if not done or finish_reason not in {"stop", "length"}:
            raise BenchmarkEvidenceError("stream missing successful finish reason or [DONE]")
        if not isinstance(usage, dict):
            raise BenchmarkEvidenceError("missing usage")
        ct, pt = usage.get("completion_tokens"), usage.get("prompt_tokens")
        if type(ct) is not int or type(pt) is not int or ct <= 0 or pt <= 0 or t_first is None:
            raise BenchmarkEvidenceError("missing or invalid token usage/text")
        if require_answer and not "".join(text).strip():
            raise BenchmarkEvidenceError("no final answer")
        decode = (ct - 1) / (t_last - t_first) if ct > 1 and t_last > t_first else None
        return {"ttft": t_first - t0, "first_answer_s": None if t_answer is None else t_answer - t0,
                "decode": decode, "completion_tokens": ct, "prompt_tokens": pt, "finish_reason": finish_reason,
                "wall": t_end - t0, "t0": t0, "t_end": t_end, "text": "".join(text),
                "reasoning": "".join(reasoning)}


def looping(text, n=8, thresh=0.5):
    """Degenerate-output flag: share of repeated word n-grams."""
    w = text.split()
    grams = [tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1))]
    return len(grams) > 50 and 1 - len(set(grams)) / len(grams) > thresh


def document(tokens, seed, needles=3, *, marker=None):
    """Unique filler document of ~`tokens` tokens with `needles` retrieval codes at spread depths.
    Token count is approximate: the real count comes back as prompt_tokens and is what gets reported."""
    rng = random.Random(seed)
    n_words = int(tokens / 1.6)
    words = [rng.choice(WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". The secret code number {i + 1} is {c}. ")
    head = f"[doc {seed}-{time.time_ns() if marker is None else marker}] "  # defeats prefix caching
    q = "\n\nList every secret code number and its value that appears in the document above. Answer only with the codes."
    return head + " ".join(words) + q, codes


def retrieval_correct(text, codes):
    """Exact ordered codes, allowing whitespace or commas as separators only."""
    return text.replace(",", " ").split() == list(codes)


def on_ac():
    try:
        if sys.platform == "darwin":
            return "AC Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        import glob
        vals = [open(p).read().strip() for p in glob.glob("/sys/class/power_supply/*/online")]
        return not vals or "1" in vals
    except Exception:
        return True


class MemWatch(threading.Thread):
    def __init__(self, mcfg, on_trip):
        super().__init__(daemon=True)
        self.mcfg, self.on_trip, self.peak, self.tripped, self.stop = mcfg, on_trip, 0, False, threading.Event()

    def run(self):
        cap = self.mcfg.get("cap_gib", 1e9) * 2**30
        while not self.stop.wait(self.mcfg.get("interval_s", 3)):
            try:
                b = int(subprocess.run(self.mcfg["probe"], capture_output=True, text=True, timeout=30).stdout.strip() or 0)
            except Exception:
                continue
            self.peak = max(self.peak, b)
            if b > cap and not self.tripped:
                self.tripped = True
                log(f"MEMORY CAP EXCEEDED: {b / 2**30:.1f} GiB > {cap / 2**30:.1f} GiB")
                self.on_trip()


def run(cfg_path, long_ctx=None, skip_cn=False, reps=6):
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    if type(reps) is not int or not 1 <= reps <= 100:
        raise ValueError("reps must be in [1, 100]")
    if type(cfg.get("concurrency", 4)) is not int or not 1 <= cfg.get("concurrency", 4) <= 32:
        raise ValueError("concurrency must be in [1, 32]")
    srv, res, flags = Server(cfg), {"name": cfg["name"], "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, []
    if cfg.get("require_ac") and not on_ac():
        sys.exit("refusing to run on battery (require_ac)")

    def stop_server():
        if cfg.get("stop"):
            subprocess.run(cfg["stop"], capture_output=True)

    watch = MemWatch(cfg["memory"], stop_server) if cfg.get("memory", {}).get("probe") else None
    if cfg.get("launch"):
        stop_server()
        t0 = time.perf_counter()
        subprocess.run(cfg["launch"], check=True, capture_output=True)
        if watch:
            watch.start()
        deadline = t0 + cfg.get("health_timeout_s", 900)
        while not srv.healthy():
            if time.perf_counter() > deadline or (watch and watch.tripped):
                res.update(ok=False, error="server did not become healthy")
                return finish(res, flags, watch)
            time.sleep(1)
        res["startup_s"] = round(time.perf_counter() - t0, 1)
        log("healthy after", res["startup_s"], "s")
    else:
        if not srv.healthy():
            sys.exit("server not reachable and no launch command given")
        if watch:
            watch.start()
    try:
        srv.chat("Say hello.", 16)  # warm-up (not measured)
        r = srv.chat("Reply with the single word: ready", 8, temperature=0)
        if r["text"].strip().lower() != "ready" or r["finish_reason"] != "stop":
            raise BenchmarkEvidenceError("short readiness canary failed")
        res["ttft_short_ms"] = round(r["ttft"] * 1000, 1)
        res["first_answer_short_ms"] = round(r["first_answer_s"] * 1000, 1)

        c1 = []
        for i in range(reps):
            r = srv.chat(PROMPTS[i % len(PROMPTS)], 512)
            if r["decode"] is None or not math.isfinite(r["decode"]) or r["decode"] <= 0:
                raise BenchmarkEvidenceError("decode timing unavailable")
            c1.append(round(r["decode"], 2))
            if looping(r["text"]) or looping(r["reasoning"]):
                flags.append("LOOP")
                raise BenchmarkEvidenceError("looping generation")
        res["c1_decode"] = round(statistics.median(c1), 2) if c1 else None
        res["c1_all"] = c1
        log("c1 median", res["c1_decode"], c1)

        n = int(cfg.get("concurrency", 4))
        if n > 1 and not skip_cn:
            with ThreadPoolExecutor(n) as ex:
                rs = list(ex.map(lambda i: srv.chat(PROMPTS[i % len(PROMPTS)], 512), range(n)))
            if any(x["decode"] is None or looping(x["text"]) or looping(x["reasoning"]) for x in rs):
                raise BenchmarkEvidenceError("unusable concurrent stream")
            toks = sum(x["completion_tokens"] for x in rs)
            wall = max(x["t_end"] for x in rs) - min(x["t0"] for x in rs)
            res[f"c{n}_aggregate"] = round(toks / wall, 2)
            res[f"c{n}_per_stream"] = [round(x["decode"] or 0, 2) for x in rs]
            log(f"c{n} aggregate", res[f"c{n}_aggregate"])

        for L in cfg.get("prefill_lengths", [4096, 32768]):
            prompt, _ = document(L, seed=L)
            r = srv.chat(prompt, 1, temperature=0.0, require_answer=False)
            res[f"prefill_{L}"] = round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None
            res[f"prefill_{L}_tokens"] = r["prompt_tokens"]
            log(f"prefill ~{L}", res[f"prefill_{L}"], "tok/s over", r["prompt_tokens"], "tokens")

        if long_ctx:
            prompt, codes = document(long_ctx, seed=7)
            r = srv.chat(prompt, 256, temperature=0.0)
            res["long"] = {"prompt_tokens": r["prompt_tokens"], "ttft_s": round(r["ttft"], 1),
                           "prefill": round(r["prompt_tokens"] / r["ttft"], 1) if r["prompt_tokens"] else None,
                           "decode": r["decode"] and round(r["decode"], 2),
                           "retrieval": f"{sum(c in r['text'] for c in codes)}/{len(codes)}"}
            log("long", res["long"])
            if not retrieval_correct(r["text"], codes) or r["finish_reason"] != "stop":
                flags.append("QUALITY_FAIL")
                raise BenchmarkEvidenceError("long-context retrieval failed")
        res["ok"] = True
    except Exception as e:
        res.update(ok=False, error=repr(e)); flags.append("REQ_FAIL")
    return finish(res, flags, watch)


def finish(res, flags, watch):
    if watch:
        watch.stop.set()
        res["mem_peak_gib"] = round(watch.peak / 2**30, 2)
        if watch.tripped:
            flags.append("MEM_CAP"); res["ok"] = False
    if not on_ac():
        flags.append("ON_BATTERY"); res["ok"] = False
    res["flags"] = sorted(set(flags))
    with open("ledger.jsonl", "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))
    return res


def show(path="ledger.jsonl"):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    agg = sorted({k for d in rows for k in d if k.startswith("c") and k.endswith("_aggregate")})
    pre = sorted({k for d in rows for k in d if k.startswith("prefill_") and k[8:].isdigit()}, key=lambda k: int(k[8:]))
    keys = ["c1_decode", *agg, *pre, "ttft_short_ms", "first_answer_short_ms", "startup_s", "mem_peak_gib"]
    print("name".ljust(24) + "".join(k[:13].rjust(14) for k in keys) + "  flags")
    for d in rows:
        print(d["name"][:24].ljust(24) + "".join(str(d.get(k, "-"))[:13].rjust(14) for k in keys) + "  " + ",".join(d.get("flags", [])))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] not in ("run", "show"):
        sys.exit(__doc__)
    if a[0] == "show":
        show(*(a[1:2]))
    else:
        opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d
        result = run(a[1], long_ctx=int(opt("--long")) if opt("--long") else None, skip_cn="--skip-cN" in a, reps=int(opt("--reps", 6)))
        sys.exit(0 if result.get("ok") else 1)
