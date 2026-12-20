"""Measure launch time per pinned model revision and machine without uploading data."""
import argparse
import hashlib
import json
from pathlib import Path
import time

STAGES = ("start","plan","load","pass","improvement","live")


def record(root, model, revision, machine, stage, receipt="", now=None):
    if stage not in STAGES or not all((model, revision, machine)):
        raise ValueError("model, revision, machine and stage are required")
    if stage not in ("start","plan") and not receipt:
        raise ValueError("supply the evidence identifier with --receipt")
    subject = dict(model=model, revision=revision, machine=machine)
    key = hashlib.sha256(json.dumps(subject,sort_keys=True).encode()).hexdigest()
    d = root/key
    d.mkdir(parents=True,exist_ok=True)
    t = time.time() if now is None else now
    if stage!="start" and not (d/"start.json").exists():
        raise ValueError("record start before timing a milestone")
    if stage!="start" and t<json.loads((d/"start.json").read_text())["at"]:
        raise ValueError("clock moved backwards")
    path = d/(stage+".json")
    try:
        with path.open("x") as f:
            json.dump(dict(subject,stage=stage,at=t,receipt=receipt),f)
    except FileExistsError:
        pass
    events={p.stem:json.loads(p.read_text()) for p in d.glob("*.json")}
    return dict(subject,seconds={k:round(events[k]["at"]-events["start"]["at"],3) if k in events else None for k in STAGES})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("revision")
    p.add_argument("machine")
    p.add_argument("stage",choices=STAGES)
    p.add_argument("--receipt",default="")
    p.add_argument("--root",type=Path,default=Path.home()/".local/state/inference-lab/launches")
    args=p.parse_args()
    print(json.dumps(record(**vars(args)),indent=2))
