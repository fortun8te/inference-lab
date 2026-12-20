#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Two-stage Nsight capture with SOL classification and sectional re-run.

Stage 1 runs nsys over the workload contract (one prefill followed by
32 decode tokens), exports the CUDA kernel summary CSV, and ranks the
five slowest kernels through profiler.py. Stage 2 runs ncu targeted at
the top two kernels with SpeedOfLight metrics and classifies each
kernel against the memory/compute ceilings. Stage 3 re-runs ncu as a
sectional pass on the kernels of the dominant class.

Nothing executes without --execute. Dry-run only prints the plan, the
same convention as refine.py. The diagnosis written with --execute is
compact JSON for refine: kernel names and numbers only, artifact
basenames instead of paths, so it is safe to share.

Usage (direct):
  python3 capture.py --out-dir captures -- python3 -m serve --once
  python3 capture.py --execute --out-dir captures -- python3 -m serve --once

Usage (delegated, via the opt CLI):
  opt profile --capture --out-dir captures -- python3 -m serve --once
  opt profile --capture --execute --out-dir captures -- python3 -m serve --once

Exit codes: 0 = plan printed or diagnosis written; 2 = bad input or a
capture step failed. The workload contract is recorded in every plan
and diagnosis; capture cannot prove from kernel names alone that the
target ran exactly one prefill and 32 decode steps, so the run is only
as honest as the target command supplied.

SOL classes are a heuristic over ncu percent-of-peak metrics, not a
proof of cause: memory-bound, compute-bound, dual-bound (both ceilings
near), latency-bound (neither ceiling approached), balanced, unknown.
"""
import argparse
import csv
import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

import profiler

__all__ = [
    "SCHEMA", "WORKLOAD", "TOP_NSYS", "TOP_NCU", "SOL_METRICS",
    "build_nsys_plan", "build_ncu_plan", "build_sectional_plan",
    "classify_sol", "parse_ncu_csv", "diagnose", "run_capture", "main",
]

SCHEMA = "inference-lab.capture.diagnosis/v1"
WORKLOAD = dict(prefills=1, decode_tokens=32)
TOP_NSYS = 5
TOP_NCU = 2
NEAR_SOL_PCT = 75.0
MARGIN_PCT = 15.0
LATENCY_PCT = 50.0
SOL_METRICS = (
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,"
    "sm__throughput.avg.pct_of_peak_sustained_elapsed,"
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed,"
    "sm__warps_active.avg.pct_of_peak_sustained_active"
)
_DRAM_KEYS = ("dram_throughput", "dram throughput", "dram", "memory throughput")
_SM_KEYS = ("sm throughput", "compute throughput", "sm_throughput")


def _validate_target(target):
    if not isinstance(target, (list, tuple)) or not target:
        raise ValueError("target command must be a non-empty list")
    if not all(isinstance(part, str) and part for part in target):
        raise ValueError("target command parts must be non-empty strings")
    return [str(part) for part in target]


def _validate_top(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("%s must be a positive integer" % name)
    return value


def build_nsys_plan(target, rep_path, csv_path):
    """Stage 1 commands: nsys profile, then stats export to CSV."""
    target = _validate_target(target)
    profile = ["nsys", "profile", "--stats=false", "--trace=cuda,nvtx",
               "-o", str(rep_path), "--"] + target
    export = ["nsys", "stats", "--report", "cuda_gpu_kern_sum",
              "--format", "csv", "--output", "-", str(rep_path)]
    return dict(stage="nsys-top5", workload=dict(WORKLOAD),
                commands=[profile, export],
                artifacts=[Path(rep_path).name, Path(csv_path).name])


def _kernel_regex(kernel_names):
    parts = []
    for name in kernel_names:
        name = str(name).strip()
        if name:
            parts.append(re.escape(name))
    if not parts:
        raise ValueError("at least one kernel name is required")
    return "regex:(%s)" % "|".join(parts)


def build_ncu_plan(target, kernel_names, csv_path, section=None):
    """One ncu pass targeted at the given kernels, CSV log output."""
    target = _validate_target(target)
    argv = ["ncu", "--csv", "--log-file", str(csv_path),
            "--kernel-name-base","demangled","--kernel-name", _kernel_regex(kernel_names),
            "--launch-skip", "5", "--launch-count", "3", "--section", "SpeedOfLight", "--metrics", SOL_METRICS]
    for part in (section if isinstance(section,list) else [section]):
        if part and part!="SpeedOfLight":
            argv += ["--section",str(part)]
    argv += ["--"] + target
    return dict(stage="ncu-sol", kernels=[str(n) for n in kernel_names],
                section=section, commands=[argv],
                artifacts=[Path(csv_path).name])


def build_sectional_plan(target, kernel_names, csv_by_kernel):
    """Stage 3: one sectional ncu re-run per dominant-class kernel."""
    steps = []
    for name in kernel_names:
        step = build_ncu_plan(target, [name], csv_by_kernel[name],
                              section="SpeedOfLight")
        step["stage"] = "sectional"
        steps.append(step)
    return steps


def _pct(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(str(value).replace("%", "").strip())
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return max(0.0, min(100.0, number))


def classify_sol(dram_pct, sm_pct):
    """Classify one kernel from DRAM and SM percent-of-peak metrics."""
    dram, sm = _pct(dram_pct), _pct(sm_pct)
    if dram is None and sm is None:
        return "unknown"
    if dram is None:
        dram = 0.0
    if sm is None:
        sm = 0.0
    if dram >= NEAR_SOL_PCT and sm >= NEAR_SOL_PCT:
        return "dual-bound"
    if dram >= NEAR_SOL_PCT and dram - sm >= MARGIN_PCT:
        return "memory-bound"
    if sm >= NEAR_SOL_PCT and sm - dram >= MARGIN_PCT:
        return "compute-bound"
    if max(dram, sm) < LATENCY_PCT:
        return "latency-bound"
    return "balanced"


def _norm(text):
    return " ".join(str(text).strip().lower().replace("_", " ").split())


def _metric_kind(norm_name):
    if any(key in norm_name for key in _DRAM_KEYS):
        return "dram_pct"
    if any(key in norm_name for key in _SM_KEYS):
        return "sm_pct"
    if "warps_active" in norm_name or "occupancy" in norm_name:
        return "occupancy_pct"
    return None


def parse_ncu_csv(path):
    """Parse an ncu CSV export into per-kernel SOL metrics.

    Accepts the long form ncu --csv prints (rows carrying Kernel Name,
    Metric Name and Metric Value) and a wide form with one row per
    kernel and DRAM/SM throughput columns. Returns
    {kernel: {dram_pct, sm_pct, occupancy_pct}} with missing metrics
    as None. Percent values are clamped to 0-100.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("empty ncu csv: %s" % Path(path).name)
    for index,line in enumerate(lines):
        if "kernel name" in line.lower():
            lines=lines[index:]
            break
    sample = next(csv.reader([lines[0]]))
    header = {_norm(col): i for i, col in enumerate(sample)}
    kernel_i = next((header[k] for k in ("kernel name", "kernel", "name")
                     if k in header), None)
    if kernel_i is None:
        raise ValueError("ncu csv needs a kernel name column")
    metric_i = next((header[k] for k in ("metric name", "metric")
                     if k in header), None)
    value_i = next((header[k] for k in ("metric value", "value")
                    if k in header), None)
    values={}
    def add(entry,key,raw):
        v=_pct(raw)
        if v is not None:
            data=values.setdefault((id(entry),key),[])
            data.append(v)
            entry[key]=statistics.median(data)
    rows = list(csv.reader(lines[1:]))
    out = {}
    if metric_i is not None and value_i is not None:
        for row in rows:
            if len(row) <= max(kernel_i, metric_i, value_i):
                continue
            kind = _metric_kind(_norm(row[metric_i]))
            if kind is None:
                continue
            entry = out.setdefault(row[kernel_i].strip(),
                                   dict(dram_pct=None, sm_pct=None,
                                        occupancy_pct=None))
            add(entry,kind,row[value_i])
    else:
        kind_by_i = {i: _metric_kind(_norm(col))
                     for i, col in enumerate(sample)}
        for row in rows:
            if len(row) <= kernel_i or not row[kernel_i].strip():
                continue
            entry = out.setdefault(row[kernel_i].strip(),
                                   dict(dram_pct=None, sm_pct=None,
                                        occupancy_pct=None))
            for i, kind in kind_by_i.items():
                if kind and i < len(row):
                    add(entry,kind,row[i])
    if not out:
        raise ValueError("no kernel metrics found in ncu csv")
    return out


def _compact_top(summary, limit):
    rows = []
    for row in summary.get("top", [])[:limit]:
        rows.append(dict(
            rank=row["rank"], name=row["name"],
            total_ms=round(float(row["total_ms"]), 6),
            share_pct=round(float(row["share_pct"]), 4),
            count=int(row["count"]),
            bandwidth_gb_s=(None if row.get("bandwidth_gb_s") is None
                            else round(float(row["bandwidth_gb_s"]), 4))))
    return rows


def _dominant_class(classified):
    """Winning SOL class; ties break by the higher percent-of-peak."""
    if not classified:
        return None
    def score(cls):
        members = [m for m in classified if m["class"] == cls]
        peak = max(max(m["dram_pct"] or 0.0, m["sm_pct"] or 0.0)
                   for m in members)
        return (len(members), peak)
    return max({m["class"] for m in classified}, key=score)


def _clean_paths(obj, path_names):
    """Copy obj replacing full artifact paths with their basenames."""
    if not path_names:
        return obj
    if isinstance(obj, str):
        return path_names.get(obj, obj)
    if isinstance(obj, list):
        return [_clean_paths(item, path_names) for item in obj]
    if isinstance(obj, dict):
        return {key: _clean_paths(value, path_names)
                for key, value in obj.items()}
    return obj


def diagnose(summary, ncu_metrics, nsys_plan, ncu_plan, sectional_steps,
             executed=True, path_names=None):
    """Assemble the compact diagnosis dict shared by plan and result.

    Artifact paths in embedded commands are stored as basenames only,
    matching the profiler receipt convention.
    """
    top5 = _compact_top(summary, TOP_NSYS) if summary else []
    top_names = [row["name"] for row in top5]
    classified = []
    for name in top_names[:TOP_NCU]:
        metrics = ncu_metrics.get(name) if ncu_metrics else None
        if metrics is None and ncu_metrics:
            for known, value in ncu_metrics.items():
                if name in known or known in name:
                    metrics = value
                    break
        dram = metrics.get("dram_pct") if metrics else None
        sm = metrics.get("sm_pct") if metrics else None
        classified.append(dict(
            name=name, dram_pct=dram, sm_pct=sm,
            occupancy_pct=(metrics.get("occupancy_pct")
                           if metrics else None),
            **{"class": classify_sol(dram, sm)}))
    dominant = _dominant_class(
        [m for m in classified if m["class"] != "unknown"]) \
        if classified else None
    sectional_targets = [s["kernels"][0] for s in sectional_steps]
    return dict(
        schema=SCHEMA, executed=bool(executed), workload=dict(WORKLOAD),
        stage1=dict(top5=top5, total_ms=(summary or {}).get("total_ms"),
                    kernel_count=(summary or {}).get("kernel_count")),
        stage2=dict(kernels=classified, dominant_class=dominant),
        sectional=dict(targets=sectional_targets,
                       steps=_clean_paths(sectional_steps, path_names)),
        plan=dict(nsys=_clean_paths(nsys_plan, path_names),
                  ncu=_clean_paths(ncu_plan, path_names)))


def _default_runner(argv, timeout=None):
    return subprocess.run(argv, timeout=timeout, check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True)


def run_capture(target, out_dir=".", prefix="capture", execute=False,
                runner=None, timeout=600, top_ncu=TOP_NCU):
    """Plan or run the two-stage capture; return the diagnosis dict.

    Artifact paths live under out_dir with the given prefix. Without
    execute nothing runs and nothing is written. With execute the
    runner runs stage 1, profiler ranks the kernels, stage 2 targets
    the top kernels, and the sectional re-run follows the dominant
    SOL class. The caller writes the returned dict (see main).
    """
    target = _validate_target(target)
    top_ncu = _validate_top(top_ncu, "top_ncu")
    out_dir = Path(out_dir)
    rep = out_dir / ("%s.nsys-rep" % prefix)
    nsys_csv = out_dir / ("%s.nsys.csv" % prefix)
    ncu_csv = out_dir / ("%s.ncu.csv" % prefix)
    nsys_plan = build_nsys_plan(target, rep, nsys_csv)
    template_ncu = dict(
        stage="ncu-sol", kernels="top-%d from stage 1" % top_ncu,
        section=None, metrics=SOL_METRICS,
        commands=[["ncu", "--csv", "--kernel-name", "<top kernels>",
                   "--launch-skip", "5", "--launch-count", "3", "--section", "SpeedOfLight", "--metrics", SOL_METRICS,
                   "--log-file", ncu_csv.name, "--"] + target],
        artifacts=[ncu_csv.name], workload=dict(WORKLOAD))
    path_names = {str(rep): rep.name, str(nsys_csv): nsys_csv.name,
                  str(ncu_csv): ncu_csv.name}
    if not execute:
        planned = dict(template_ncu)
        planned["stage"] = "ncu-sol-planned"
        return diagnose(None, {}, nsys_plan, planned, [], executed=False,
                        path_names=path_names)
    run = runner or _default_runner
    out_dir.mkdir(parents=True,exist_ok=True)
    if not re.fullmatch(r"[a-zA-Z0-9._-]+",prefix) or prefix in (".",".."):
        raise ValueError("invalid prefix")
    out_dir.mkdir(parents=True,exist_ok=True)
    if any(out_dir.glob(prefix+".*")):
        raise ValueError("capture prefix in use")
    for argv in nsys_plan["commands"]:
        done=run(argv,timeout)
        if argv[1]=="stats":
            nsys_csv.write_text(done.stdout)
    summary = profiler.summarize_trace(nsys_csv, top_n=TOP_NSYS)
    top_names = [row["name"] for row in summary["top"]][:top_ncu]
    if not top_names:
        raise ValueError("stage 1 produced no kernels to profile")
    ncu_plan = dict(stage="ncu-sol",commands=[],kernels=top_names)
    metrics={}
    for i,name in enumerate(top_names):
        dest=out_dir/(prefix+".sol-"+str(i)+".csv")
        path_names[str(dest)]=dest.name
        command=build_ncu_plan(target,[name],dest)["commands"][0]
        ncu_plan["commands"].append(command)
        run(command,timeout)
        metrics.update(parse_ncu_csv(dest))
    classified = []
    for name in top_names:
        found = metrics.get(name)
        if found is None:
            for known, value in metrics.items():
                if name in known or known in name:
                    found = value
                    break
        dram = found.get("dram_pct") if found else None
        sm = found.get("sm_pct") if found else None
        classified.append(dict(name=name, dram_pct=dram, sm_pct=sm,
                               occupancy_pct=(found.get("occupancy_pct")
                                              if found else None),
                               **{"class": classify_sol(dram, sm)}))
    dominant = _dominant_class(
        [m for m in classified if m["class"] != "unknown"])
    steps=[]
    for i,m in enumerate(classified):
        if m["class"]=="unknown":
            raise ValueError("missing SOL metrics for "+m["name"])
        sections={"memory-bound":["MemoryWorkloadAnalysis"],"compute-bound":["ComputeWorkloadAnalysis"],
                  "dual-bound":["MemoryWorkloadAnalysis","ComputeWorkloadAnalysis"]}.get(m["class"],
                  ["LaunchStats","Occupancy","WarpStateStats"])
        dest=out_dir/(prefix+".sectional-"+str(i)+".csv")
        path_names[str(dest)]=dest.name
        steps.append(build_ncu_plan(target,[m["name"]],dest,sections))
    for step in steps:
        for argv in step["commands"]:
            run(argv, timeout)
    return diagnose(summary, metrics, nsys_plan, ncu_plan, steps,
                    executed=True, path_names=path_names)


def _strip_delegation(argv):
    argv = list(argv)
    if argv[:2] == ["profile", "--capture"]:
        return argv[2:]
    if argv[:1] == ["--capture"]:
        return argv[1:]
    return argv


def main(argv=None):
    """CLI entry point; also accepts an opt profile --capture prefix."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("."),
                        help="directory for capture artifacts")
    parser.add_argument("--prefix", default="capture",
                        help="artifact filename prefix (default capture)")
    parser.add_argument("--diagnosis", type=Path, default=None,
                        help="diagnosis JSON path (default "
                             "<out-dir>/<prefix>.diagnosis.json); "
                             "new file only, refused when it exists")
    parser.add_argument("--execute", action="store_true",
                        help="run nsys/ncu now (default is dry-run plan)")
    parser.add_argument("--timeout", type=int, default=600,
                        help="per-command timeout in seconds")
    parser.add_argument("--json", action="store_true",
                        help="print machine-readable JSON (the default)")
    parser.add_argument("target", nargs=argparse.REMAINDER,
                        help="target command after --, e.g. -- python3 -m serve")
    args = parser.parse_args(_strip_delegation(
        sys.argv[1:] if argv is None else argv))
    target = list(args.target or [])
    if target and target[0] == "--":
        target = target[1:]
    if not target:
        parser.error("target command required after --")
    diagnosis_path = args.diagnosis or (
        args.out_dir / ("%s.diagnosis.json" % args.prefix))
    try:
        if args.execute and diagnosis_path.exists():
            raise ValueError("diagnosis already exists")
        result = run_capture(target, out_dir=args.out_dir,
                             prefix=args.prefix, execute=args.execute,
                             timeout=args.timeout)
        payload = dict(result)
        payload_path = None
        if args.execute:
            text = json.dumps(result, indent=2, sort_keys=True,
                              allow_nan=False)
            Path(diagnosis_path).parent.mkdir(parents=True,
                                              exist_ok=True)
            with Path(diagnosis_path).open("x") as handle:
                handle.write(text + "\n")
            payload_path = Path(diagnosis_path).name
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(json.dumps({"error": str(exc)}, sort_keys=True),
              file=sys.stderr)
        return 2
    if payload_path:
        payload["diagnosis_name"] = payload_path
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
