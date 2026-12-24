#!/usr/bin/env python3
"""Local inference planning, cache isolation tests and matched speed trials."""
import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import secrets
import statistics
import time
import urllib.request


def plan(config, context, lanes, bits, budget_gib, weights_gib):
    """Only estimate ordinary full attention. No silent guesses for hybrid state."""
    c = config.get("text_config", config)
    name = c.get("model_type", "unknown")
    result = dict(architecture=name, context=context, lanes=lanes, kv_bits=bits,
                  status="inspect loader and measure cache allocation")
    if not all(math.isfinite(x) for x in (context,lanes,bits,budget_gib,weights_gib)) or min(context, lanes, bits) <= 0 or budget_gib <= 0 or weights_gib < 0:
        raise ValueError("invalid capacity")
    if (not c.get("head_dim") and c.get("num_attention_heads") and (c.get("hidden_size") or 0) % c["num_attention_heads"]) or any(c.get(k) for k in ("sliding_window","layer_types","kv_lora_rank","linear_num_key_heads","ssm_state_size","recurrent_layers")):
        return result
    h = c.get("num_attention_heads")
    d = c.get("head_dim") or (c.get("hidden_size", 0) // h if h else 0)
    dims = [d, c.get("num_key_value_heads", h), c.get("num_hidden_layers")]
    if not all(isinstance(v,int) and v > 0 for v in dims):
        return result
    kv = 2 * math.prod(dims) * context * lanes * bits / 8 / 2**30
    left = budget_gib - weights_gib - kv
    result.update(kv_gib=kv, remaining_gib=left,
                  status="over budget" if left < 0 else "provisional, check scratch and runtime overhead")
    if context > (c.get("max_position_embeddings") or math.inf):
        result["status"] = "beyond declared context"
    return result


def ask(port, body, timeout=15):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type":"application/json"})
        res = conn.getresponse()
        if res.status != 200:
            raise OSError("endpoint returned HTTP %d" % res.status)
        return json.loads(res.read(1048576))
    finally:
        conn.close()


def judge(arms, *, tasks_per_batch=1):
    """Compare equal-sized batches; throughput counts successful tasks, not batches."""
    if type(tasks_per_batch) is not int or tasks_per_batch < 1:
        raise ValueError("tasks_per_batch must be a positive integer")
    if len(arms) < 4 or len(arms)%4 or "".join(x["arm"] for x in arms) != "ABBA"*(len(arms)//4):
        return {"verdict":"incomplete"}
    if not all(x["correct"] for x in arms):
        return {"verdict":"quality-fail"}
    if not all(math.isfinite(x["seconds"]) and x["seconds"] > 0 for x in arms):
        return {"verdict":"invalid"}
    a = [x["seconds"] for x in arms if x["arm"]=="A"]
    b = [x["seconds"] for x in arms if x["arm"]=="B"]
    gains = [100*(x/y-1) for x,y in zip(a,b)]
    drift = max(max(s)/min(s)-1 for s in (a,b))
    verdict = "noisy" if drift > .15 else "screen-only"
    if len(a) >= 4 and drift <= .15 and min(gains) >= 5:
        verdict = "candidate"
    return dict(verdict=verdict, paired_gain_pct=gains, drift_pct=100*drift,
                tasks_min_a=60*tasks_per_batch/statistics.mean(a),
                tasks_min_b=60*tasks_per_batch/statistics.mean(b))


def trial(model, send, repeats=2, blocks=64, compare=False):
    """Prefix layout test by default. In engine mode send routes A and B to different ports."""
    if not 1 <= repeats <= 12 or not 1 <= blocks <= 8192:
        raise ValueError("invalid trial size")
    arms = []
    for _ in range(repeats):
        pairs = {}
        for index,arm in enumerate("ABBA"):
            salt = secrets.token_hex(8)
            prefix = "Document "+salt+"\n"+"Blue stone. Quiet sea. Green leaf.\n"*blocks
            keys = [str(100000+secrets.randbelow(900000)) for _ in range(2)]
            while keys[0] == keys[1]:
                keys[1] = str(100000+secrets.randbelow(900000))
            if compare:
                salt, keys = pairs.setdefault(index//2, (salt,keys))
                prefix = "Document "+salt+"\n"+"Blue stone. Quiet sea. Green leaf.\n"*blocks
            for i, key in enumerate(keys):
                doc = prefix
                if i and arm=="A" and not compare:
                    doc = prefix.replace(salt, secrets.token_hex(8), 1)
                prompt = doc+"\nCurrent record code: "+key+". Reply with only the six digits of the current code."
                body = dict(model=model, messages=[dict(role="user",content=prompt)],
                            temperature=0, stream=False, max_tokens=48)
                start = time.perf_counter()
                response = send(arm,body)
                elapsed = time.perf_counter()-start
                answer = response["choices"][0]["message"]["content"] or ""
                ok = answer.strip()==key
                usage = response.get("usage") or {}
                n = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                if not i:
                    prime = ok
                    continue
                arms.append(dict(arm=arm,seconds=elapsed,correct=prime and ok,
                                 prompt_tokens=usage.get("prompt_tokens"),cached_tokens=n,
                                 answer_hash=hashlib.sha256(answer.strip().encode()).hexdigest()))
    return dict(model=model, at=int(time.time()), mode="engine" if compare else "prefix",
                blocks=blocks, arms=arms, **judge(arms))


def watch(repos, path, fetch=None):
    """Keep the last good per-repository snapshot on partial failure."""
    old = json.loads(path.read_text()) if path.exists() else {}
    new = dict(old)
    errors, changes = [], []
    def pull(repo):
        url = "https://api.github.com/repos/"+repo+"/pulls?state=all&sort=updated&direction=desc&per_page=50"
        with urllib.request.urlopen(url,timeout=12) as res:
            return json.load(res)
    for repo in repos:
        try:
            rows = (fetch or pull)(repo)
            seen = {str(r["number"]):dict(title=r["title"][:180],sha=r["head"]["sha"],
                    status="merged" if r.get("merged_at") else r["state"],url=r["html_url"]) for r in rows}
            changes.extend(dict(repo=repo,number=k,**v) for k,v in seen.items() if old.get(repo,{}).get(k)!=v)
            new[repo] = seen
        except (OSError,ValueError,TypeError,KeyError,http.client.HTTPException):
            errors.append(repo)
    tmp = path.with_suffix(".tmp."+secrets.token_hex(4))
    tmp.write_text(json.dumps(new,indent=2))
    os.replace(tmp,path)
    return dict(errors=errors,changes=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    p = sub.add_parser("plan")
    p.add_argument("config",type=Path)
    p.add_argument("--weights",type=float,required=True)
    p.add_argument("--budget",type=float,required=True)
    p.add_argument("--context",type=int,default=16384)
    p.add_argument("--lanes",type=int,default=1)
    p.add_argument("--bits",type=float,default=16)
    p = sub.add_parser("test")
    p.add_argument("model")
    p.add_argument("port",type=int)
    p.add_argument("--candidate",type=int)
    p.add_argument("--blocks",type=int,default=64)
    p.add_argument("--repeats",type=int,default=2)
    p.add_argument("--receipt",type=Path,required=True)
    p = sub.add_parser("watch")
    p.add_argument("--state",type=Path,default=Path("watch.json"))
    p.add_argument("repos",nargs="*",default=["jesdga95/basalt","Niko1221/Strata","ashhart/TensorFold","ggml-org/llama.cpp","ml-explore/mlx-lm"])
    a = parser.parse_args()
    if a.action=="plan":
        result = plan(json.loads(a.config.read_text()),a.context,a.lanes,a.bits,a.budget,a.weights)
    elif a.action=="watch":
        result = watch(a.repos,a.state)
    else:
        if a.port==a.candidate:
            parser.error("use distinct ports for the two engines")
        def send(arm,body):
            return ask(a.candidate if arm=="B" and a.candidate else a.port,body)
        result = trial(a.model,send,a.repeats,a.blocks,bool(a.candidate))
        with a.receipt.open("x") as f:
            json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))
    return int(bool(result.get("errors")) or result.get("verdict") in ("quality-fail","invalid","incomplete"))

if __name__=="__main__":
    raise SystemExit(main())
