"""One-operation device experiments in an owned detached Git checkout."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import uuid

import power

HERE=Path(__file__).resolve().parent
STAGES=["smoke","shapes","stability","determinism","tails"]
BW={"pc-5080":893,"mac":400}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def target(report, fallback="rmsnorm"):
    if not report:
        return fallback,{}
    rows=report.get("stage1",report).get("top5",[])
    if not rows:
        raise ValueError("no hot kernel in trace")
    name=rows[0]["name"]
    match=re.search(r"rms[_ :.-]*norm",name,re.I)
    return ("rmsnorm" if match else name),dict(kernel=name,diagnosis=report.get("stage2",{}))


def gate(data):
    flags=data.get("stages",[])
    if not isinstance(flags,list) or len(flags)!=5:
        return "missing gate evidence"
    return next((name for name,flag in zip(STAGES,flags) if flag is not True),None)


def metric(row, machine):
    vals=row["durations_ns"]
    moved=row["bytes_moved"]
    if len(vals)!=30 or any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in vals):
        raise ValueError("expected 30 positive device durations")
    if type(moved)!=int or moved<=0:
        raise ValueError("missing byte count")
    median=statistics.median(vals)
    watts=row.get("W_avg")
    gbps=moved/median
    return dict(ns=median,bytes=moved,GB_s=gbps,sol=gbps/BW[machine],W_avg=watts,
                GB_s_W=gbps/watts if watts and watts>0 else None,
                peak_temp_C=row.get("peak_temp_C"),noise=statistics.median(abs(v-median) for v in vals)/median)


def judge(arms):
    if len(arms)!=4 or len({a["bytes"] for a in arms})!=1:
        raise ValueError("unmatched ABBA")
    a,b,c,d=arms
    gain=(a["ns"]+d["ns"])/(b["ns"]+c["ns"])-1
    noise=max(abs(a["ns"]-d["ns"])/min(a["ns"],d["ns"]),
              abs(b["ns"]-c["ns"])/min(b["ns"],c["ns"]),*(x["noise"] for x in arms))
    bar=max(.03,2*noise)
    keep=gain>bar and min(a["ns"]/b["ns"],d["ns"]/c["ns"])>1
    plausible=all(x["sol"]<=1 for x in arms)
    eff=[x.get("GB_s_W") for x in arms]
    tie=("B" if eff[1]+eff[2]>eff[0]+eff[3] else "A") if all(eff) and abs(gain)<=bar else None
    return dict(gain=gain,noise=noise,threshold=bar,keep=keep and plausible,
                efficiency_preference=tie,reason="check cache or byte accounting" if not plausible else
                "paired win" if keep else "below noise or reversed pair")


def stop(reverts,sol,ratio,machine="pc-5080"):
    if reverts>=5:return "five consecutive reverts"
    if machine=="mac" and sol>=.85:return "85% Mac bandwidth"
    if sol>=.88:return "88% bandwidth"
    if ratio>=2:return "2x baseline"
    return None


def memory(ledger,history,op,machine):
    relevant=lambda x:x.get("op")==op and x.get("machine") in (machine,"both")
    ideas=[x for x in ledger if relevant(x) and x.get("kind")!="anti_pattern"]
    anti=[{"risk":x["idea"][:360],"source":x.get("pr_url")} for x in ledger
          if x.get("kind")=="anti_pattern" and x.get("machine") in ("both",machine) and x.get("op") in ("review",op)]
    failed=[x for x in history if relevant(x) and not x.get("keep")]
    wins=[dict(idea="threads="+str(x["threads"]),status="measured",gain=x["gain"]) for x in history if relevant(x) and x.get("keep")]
    return dict(anti_patterns=anti[-5:],ideas=(wins[::-1]+ideas)[:5],failures=[{k:x.get(k) for k in ("threads","reason","hash")} for x in failed[-5:]])


def mutate(text,n):
    if n not in (32,64,128,256):
        raise ValueError("unknown thread count")
    return re.sub(r"((?:kCandidateThreads|CTG) = )256;",lambda m:m[1]+str(n)+"; /* measured variant */",text)


def git(repo,*args):
    return subprocess.check_output(["git","-C",str(repo),*args],text=True,stderr=subprocess.PIPE).strip()


def change(repo,source,accepted):
    rel=str(source.relative_to(repo))
    if accepted:
        git(repo,"add","--",rel)
        git(repo,"-c","user.name=Local Lab","-c","user.email=lab@localhost","commit","-qm","Keep verified candidate","--allow-empty")
    else:
        git(repo,"restore","--source=HEAD","--worktree","--",rel)


def device(repo, variant, phase, machine, context):
    cmd=[sys.executable,"-B",str(repo/"kernels/adapter.py")]
    payload=json.dumps(dict(variant=variant,op="rmsnorm",phase=phase,context=context))
    def call():
        r=subprocess.run(cmd,cwd=repo,input=payload,text=True,capture_output=True,timeout=30)
        if r.returncode:
            raise ValueError(r.stderr[-260:] or "gate failed")
        return json.loads(r.stdout)
    if phase=="gate":
        return call()
    with power.sample_power("mac" if machine=="mac" else "nvidia",interval_s=.15) as p:
        row=call()
    # Sparse samples do not establish device energy for a microsecond event.
    if p.get("samples",0)>=3:
        row.update(W_avg=p.get("W_avg"),peak_temp_C=p.get("peak_temp_C"))
    return row


def run(root,state,machine,report=None,execute=False,variants=(256,128,64,32),worker=device,guard=None,knowledge=None):
    op,diag=target(report)
    if op!="rmsnorm":
        return dict(state="unsupported",op=op,reason="no verified standalone adapter for this operation")
    if not execute:
        return dict(state="preview",op=op,machine=machine,stages=STAGES,threads=variants,profile=diag)
    root=Path(root).resolve()
    state=Path(state).resolve()
    state.mkdir(parents=True,exist_ok=True)
    job=state/uuid.uuid4().hex
    job.mkdir()
    (job/"owner.json").write_text(json.dumps(dict(owner="inference-lab",schema=2)))
    repo=job/"work"
    revision=git(root,"rev-parse","HEAD")
    git(root,"worktree","add","--detach",str(repo),revision)
    src=repo/"kernels"/("rmsnorm_metal.mm" if machine=="mac" else "rmsnorm_cuda.cu")
    text=src.read_text()
    ledger=[json.loads(l) for l in (repo/"data/kernel_idioms.jsonl").read_text().splitlines() if l.strip()]
    if knowledge:
        path=knowledge/"kernel_idioms.jsonl"
        if path.is_file():
            ledger=[json.loads(line) for line in path.read_text().splitlines() if line]+ledger
        checklist=knowledge/"edge_cases.json"
        if checklist.is_file():
            diag["review_checklist"]=list(json.loads(checklist.read_text()))
    hist=state/"history.jsonl"
    past=[json.loads(l) for l in hist.read_text().splitlines() if l.strip()] if hist.exists() else []
    winner=None
    rejected=0
    reason="grid exhausted"
    def sample(v,phase,context):
        if guard:guard()
        return worker(repo,v,phase,machine,context)
    ctx=memory(ledger,past,op,machine)
    ctx["profile"]=diag
    if gate(sample("reference","gate",ctx)):
        raise ValueError("reference gate failed")
    ref=metric(sample("reference","bench",ctx),machine)
    check=metric(sample("reference","bench",ctx),machine)
    if abs(ref["ns"]/check["ns"]-1)>.02 or max(ref["sol"],check["sol"])>1:
        return dict(state="noisy-control",samples=[ref,check],job=str(job))
    original=ref
    for n in variants:
        if (state/"pause").exists():
            reason="paused"
            break
        if stop(0,original["sol"],1,machine):
            reason=stop(0,original["sol"],1,machine)
            break
        candidate=mutate(text,n)
        fingerprint=digest((machine+revision+candidate).encode())
        if any(x.get("hash")==fingerprint and x.get("permanent_failure") for x in past):
            continue
        ctx=memory(ledger,past,op,machine)
        ctx["profile"]=diag
        row=dict(hash=fingerprint,op=op,machine=machine,threads=n,context=ctx,keep=False)
        start=time.monotonic()
        try:
            src.write_text(candidate)
            failed=gate(sample("candidate","gate",ctx))
            if failed:
                row.update(reason=failed,permanent_failure=True)
            else:
                arms=[metric(sample(v,"bench",ctx),machine) for v in ("reference","candidate","candidate","reference")]
                row.update(judge(arms),arms=arms)
                if row["keep"] and winner and row["gain"]<=winner["gain"]+row["threshold"]:
                    row.update(keep=False,reason="did not improve incumbent")
        except (ValueError,subprocess.TimeoutExpired) as exc:
            row.update(reason=str(exc)[:280])
        finally:
            change(repo,src,row["keep"])
        row.update(wall_s=time.monotonic()-start,revision=git(repo,"rev-parse","HEAD"))
        with hist.open("a") as f:
            print(json.dumps(row,allow_nan=False),file=f)
        past.append(row)
        if row["keep"]:
            winner=row
            rejected=0
        else:
            rejected+=1
        reason=stop(rejected,max(a["sol"] for a in winner["arms"][1:3]) if winner else 0,
                    1+winner["gain"] if winner else 1,machine)
        if reason:break
    result=dict(state="candidate" if winner else "no-win",job=str(job),initial_revision=revision,stop=reason or "grid exhausted",winner=winner)
    if winner:
        (job/"winner.patch").write_text(git(repo,"diff",revision,"HEAD","--",str(src.relative_to(repo)))+"\n")
        result["promotion"]="needs engine integration and matched validation"
    (job/"result.json").write_text(json.dumps(result,indent=2))
    return result


def main(argv=None,guard=None,knowledge=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--machine",choices=BW,required=True)
    p.add_argument("--power",action="store_true",help="power sampling is already enabled when supported")
    p.add_argument("--model",help="exact full-engine integration profile")
    p.add_argument("--diagnosis",type=Path)
    p.add_argument("--state",type=Path,default=Path.home()/".local/state/inference-lab/micro")
    p.add_argument("--execute",action="store_true")
    a=p.parse_args(argv)
    if a.execute and (sys.platform=="darwin")!=(a.machine=="mac"):
        p.error("run on the selected hardware")
    result=run(HERE,a.state,a.machine,json.loads(a.diagnosis.read_text()) if a.diagnosis else None,a.execute,guard=guard,knowledge=knowledge)
    if result.get("winner") and a.model and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*",a.model):
        result["promotion_command"]="opt run "+a.model+" --promotion "+result["winner"]["hash"]+" --execute"
    print(json.dumps(result,indent=2))
    return 0 if result["state"] in ("preview","candidate","no-win") else 1

if __name__=="__main__":
    raise SystemExit(main())
