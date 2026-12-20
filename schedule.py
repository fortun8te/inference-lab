#!/usr/bin/env python3
"""Periodic, read-only discovery plus optional trials against dedicated test workers."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import time
import lab

REPOS = ["jesdga95/basalt","Niko1221/Strata","ashhart/TensorFold","ggml-org/llama.cpp",
         "ml-explore/mlx-lm","vllm-project/vllm","sgl-project/sglang","lxe/inference-optimization"]


def run(root, profiles, now=None, send=lab.ask):
    now = now or int(time.time())
    outcomes = {}
    for p in profiles:
        name = p["model"]
        identity = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
        folder = root/identity
        folder.mkdir(parents=True,exist_ok=True)
        if not p.get("dedicated") is True or (root/"pause").exists():
            outcomes[name]="disabled"
            continue
        if not all(type(v) is int and 0<v<65536 for v in (p["port"],p.get("candidate",p["port"]))) or p.get("candidate")==p["port"]:
            outcomes[name]="invalid port"
            continue
        if not all(p.get(k) for k in ("machine","revision","engine","model")) or (p.get("candidate") and not p.get("candidate_revision")):
            outcomes[name]="missing identity"
            continue
        previous = sorted(folder.glob("*.json"))
        if previous and now-int(previous[-1].stem)<86400:
            outcomes[name]="recent"
            continue
        def request(arm,body):
            if (root/"pause").exists():
                raise OSError("paused")
            return send(p.get("candidate",p["port"]) if arm=="B" else p["port"],body)
        try:
            result = lab.trial(name,request,blocks=p.get("blocks",64),compare="candidate" in p)
            result.update(profile=p,identity=identity)
            path = folder/str(now)
            path.write_text(json.dumps(result,indent=2))
            os.replace(path,path.with_suffix(".json"))
            outcomes[name]=result["verdict"]
            break
        except (OSError,ValueError,TypeError,KeyError,IndexError,http.client.HTTPException) as exc:
            outcomes[name]="deferred "+type(exc).__name__
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state",type=Path)
    parser.add_argument("--profiles",type=Path)
    parser.add_argument("--methods",action="store_true",help="Update the technique library and digest (requires curl)")
    args = parser.parse_args()
    args.state.mkdir(parents=True,exist_ok=True)
    lock=args.state/"running"
    try:
        lock.mkdir()
    except FileExistsError:
        print("Already running or interrupted. Inspect the running directory.")
        return 1
    try:
        result=lab.watch(REPOS,args.state/"sources.json")
        if result["changes"]:
            with (args.state/"changes.jsonl").open("a") as f:
                print(json.dumps(dict(at=int(time.time()),changes=result["changes"])),file=f)
        print(len(result["changes"]),"changed PRs. Unavailable sources",result["errors"])
        if args.methods:
            import techniques
            techniques.new_digest(False)
        if args.profiles:
            print(json.dumps(run(args.state,json.loads(args.profiles.read_text())),indent=2))
        return int(bool(result["errors"]))
    finally:
        lock.rmdir()


if __name__=="__main__":
    raise SystemExit(main())
