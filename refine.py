"""Bounded serial refinement for explicitly trusted local measurement adapters."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import time

import profiler


def evaluate(sample, baseline, candidate, budget=30, gain=10, *, clock=time.monotonic):
    deadline=clock()+budget
    arms=[]
    def finish(verdict, **extra):
        return dict(verdict=verdict,arms=arms,**extra)
    a,b=[],[]
    # A and B see the same inputs. A second mirrored round checks drift.
    for i,arm in enumerate("ABBAABBA"):
        remaining=deadline-clock()
        if remaining<=0:
            return finish("timeout")
        try:
            row=sample(baseline if arm=="A" else candidate, i//2, remaining)
            if clock()>deadline:
                return finish("timeout")
            ns=row["duration_ns"]
            values=row["values"]
            if type(ns) not in (int,float) or not math.isfinite(ns) or ns<=0 or not isinstance(values,list) or not values:
                return finish("invalid")
            if not all(type(v) in (float,int) and math.isfinite(v) for v in values):
                return finish("nonfinite")
        except subprocess.TimeoutExpired:
            return finish("timeout")
        except (ValueError,TypeError,KeyError,OSError,subprocess.CalledProcessError):
            return finish("worker-failed")
        arms.append(dict(arm=arm,ns=ns,case=i//2))
        (a if arm=="A" else b).append(ns)
        if i%2==0:
            previous=values
        else:
            parity=profiler.parity_check(previous,values) if arm=="B" else profiler.parity_check(values,previous)
            if not parity["passed"]:
                return finish("parity-fail",parity=parity)
            if i==1 and b[0]>a[0]*1.10:
                return finish("pruned")
    result=profiler.paired_gate(a,b,parity,min_gain_pct=gain)
    return finish(result["verdict"],gate=result,median_ratio=statistics.median(x/y for x,y in zip(a,b)))


def run(config,folder,execute=False):
    variants=config["variants"]
    if not 1<=len(variants)<=50 or not all(isinstance(v,str) and v for v in variants):
        raise ValueError("supply 1 to 50 variant IDs")
    adapter=Path(config["adapter"]).resolve(strict=True)
    identity=hashlib.sha256(adapter.read_bytes()+json.dumps(config,sort_keys=True).encode()).hexdigest()
    d=folder/identity
    best=config["reference"]
    golden={}
    def sample(variant,index,remaining):
        payload=json.dumps(dict(variant=variant,case=index))
        proc=subprocess.run([str(adapter)],input=payload,text=True,stdout=subprocess.PIPE,
                            timeout=remaining,check=True)
        row=json.loads(proc.stdout)
        if variant==config["reference"]:
            golden[index]=row["values"]
        elif index not in golden:
            sample(config["reference"],index,remaining)
        if not profiler.parity_check(golden[index],row["values"])["passed"]:
            raise ValueError("outside original parity tolerance")
        return row
    outcomes=[]
    if execute:
        d.mkdir(parents=True,exist_ok=True)
    for i,candidate in enumerate(variants):
        if (folder/"pause").exists():
            break
        receipt=d/f"{i:03}.json"
        if receipt.exists():
            row=json.loads(receipt.read_text())
            if row["baseline"]!=best or row["candidate"]!=candidate:
                raise ValueError("receipt chain changed")
        elif execute:
            row=evaluate(sample,best,candidate)
            row.update(baseline=best,candidate=candidate,identity=identity)
            with receipt.open("x") as f:
                json.dump(row,f,allow_nan=False)
        else:
            row=dict(verdict="planned")
        if row["verdict"]=="candidate":
            best=candidate
        outcomes.append(row["verdict"])
    return dict(reference=config["reference"],best=best,outcomes=outcomes,identity=identity)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("state",type=Path)
    p.add_argument("--execute",action="store_true",help="run a trusted local executable on an isolated worker")
    a=p.parse_args()
    print(json.dumps(run(json.loads(a.config.read_text()),a.state,a.execute),indent=2))
