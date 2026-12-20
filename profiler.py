#!/usr/bin/env python3
"""Offline GPU kernel profiling and paired verification for serial refinement.

Parses exported kernel traces (nsys or Metal, CSV or JSON) with the standard
library only, summarises the slowest kernels with effective memory bandwidth,
and gates a baseline/candidate pair on output parity plus paired timing.
Nothing in a trace is ever executed: files are read as data, never as code,
and no hardware, device, or network access happens here.

Usage:
  python3 profiler.py TRACE --json
  python3 profiler.py TRACE              human-readable top-5 summary
  python3 profiler.py BASE CAND --json --receipt receipt.json
      --baseline-values base.json --candidate-values cand.json --atol 1e-5

Exit codes: 0 = summary printed, or pair gate verdict is "candidate";
1 = pair gate did not pass; 2 = unreadable trace, bad input, or receipt error.

Accepted inputs (kernel name plus a duration is all that is required):
- CSV summary rows, as from `nsys stats --report cuda_gpu_kern_sum` export:
  columns such as "Total Time (ns)", "Instances", "Avg (ns)", "Name".
- CSV per-launch rows, as commonly exported from Metal tooling:
  "Kernel", "GPU Duration (us)", plus optional byte columns.
- JSON Chrome traces: {"traceEvents": [{"name": ..., "ph": "X", "dur": us}]}.
- JSON lists or {"kernels": [...]} objects with per-kernel fields such as
  name, duration_ns (or _us/_ms/_s), count, and bytes.

Duration units come from a header or field suffix when present, else from a
value suffix such as "1.5 ms". With no unit anywhere, summary-style CSV rows
(with Instances/Avg columns) are read as nanoseconds and per-launch rows as
microseconds; the summary records any assumed unit in duration_unit_assumed.

Bandwidth is effective decimal GB/s over kernel time: bytes / total_ns,
using byte counts from the trace, or --bytes / --candidate-bytes when a
trace has none. It is a measured average, not a device peak claim.

Gate verdicts mirror lab.py conventions: "candidate" requires at least
min_pairs complete pairs, parity passed, per-arm drift within
max_drift_pct, and every pair at least min_gain_pct faster. Aggregate
totals alone can never certify "candidate"; they cap at "screen-only".

Receipts are new-file JSON (schema inference-lab.profiler.receipt/v1)
holding summaries, parity and gate results, trace basenames, and SHA-256
fingerprints. Absolute paths are never stored, so receipts are safe to
publish. Existing receipt files are refused, never overwritten.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import sys
import time
from pathlib import Path

__all__ = [
    "SCHEMA", "parse_trace", "parse_trace_events", "summarize_kernels",
    "summarize_trace", "top_kernels", "effective_bandwidth_gb_s",
    "parity_check", "paired_gate", "verify_pair", "verify_traces",
    "save_receipt", "load_receipt", "record_iteration", "load_values", "main",
]

SCHEMA = "inference-lab.profiler.receipt/v1"
DEFAULT_TOP = 5
MAX_TRACE_BYTES = 256 * 1024 * 1024
MAX_EVENTS = 2_000_000
MAX_VALUES = 10_000_000

_UNIT_NS = {"ns": 1.0, "us": 1_000.0, "µs": 1_000.0, "ms": 1_000_000.0,
            "s": 1_000_000_000.0}
_NAME_KEYS = ("name", "kernel name", "kernel", "display name", "event name",
              "event", "operation", "op name")
_TOTAL_KEYS = ("total time", "total duration", "total", "gpu time",
               "kernel duration", "gpu duration", "duration", "time",
               "elapsed", "dur", "sum")
_AVG_KEYS = ("avg time", "average time", "avg", "average", "mean time", "mean")
_COUNT_KEYS = ("instances", "call count", "num calls", "count", "calls",
               "launches", "launch count", "occurrences", "invocations")
_BYTES_KEYS = ("bytes moved", "total bytes", "dram bytes", "memory bytes",
               "bytes transferred", "bytes read", "bytes", "traffic",
               "data bytes")
_VALUE_KEYS = ("tokens", "values", "output", "ids", "result")


def _norm(text):
    text = str(text).strip().lower().replace("μ", "µ")
    text = text.replace("_", " ").replace("-", " ")
    return " ".join(text.split())


def _header_unit(norm_header):
    for unit in ("ns", "µs", "us", "ms", "s"):
        if f"({unit})" in norm_header:
            return unit
    return None


def _parse_amount(value, default_unit):
    """Return (amount, unit) for a numeric cell, honouring a value suffix."""
    if isinstance(value, bool):
        raise ValueError("boolean is not a duration")
    if isinstance(value, (int, float)):
        return float(value), default_unit
    text = str(value).strip()
    if not text:
        raise ValueError("empty numeric cell")
    unit = default_unit
    for suffix in ("ns", "µs", "μs", "us", "ms", "s"):
        if text.lower().endswith(suffix):
            unit = "µs" if suffix == "μs" else suffix
            text = text[: -len(suffix)].strip()
            break
    amount = float(text.replace(",", "").strip())
    return amount, unit


def _to_ns(value, default_unit):
    amount, unit = _parse_amount(value, default_unit)
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("duration must be finite and non-negative")
    return amount * _UNIT_NS[unit]


def _to_count(value):
    if isinstance(value, bool):
        raise ValueError("boolean is not a count")
    count = int(float(str(value).replace(",", "").strip()))
    if count < 0:
        raise ValueError("count must be non-negative")
    return count


def _to_bytes(value):
    if isinstance(value, bool):
        raise ValueError("boolean is not a byte count")
    amount = float(str(value).replace(",", "").strip())
    if not math.isfinite(amount) or amount < 0:
        raise ValueError("byte count must be finite and non-negative")
    return int(round(amount))


def _read_trace_bytes(path):
    raw = Path(path).read_bytes()
    if len(raw) > MAX_TRACE_BYTES:
        raise ValueError("trace file exceeds %d bytes" % MAX_TRACE_BYTES)
    if not raw.strip():
        raise ValueError("trace file is empty")
    return raw


def _decode(raw):
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("trace file is not UTF-8 text") from exc


def _pick(norm_map, candidates):
    for key in candidates:
        if key in norm_map:
            return norm_map[key]
    return None


def _events_from_csv(text):
    sample = text.lstrip("\ufeff")
    header = sample.splitlines()[0] if sample.splitlines() else ""
    delimiter = "\t" if "\t" in header else ","
    reader = csv.DictReader(io.StringIO(sample), delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError("CSV trace has no header row")
    norm_map = {}
    for field in reader.fieldnames:
        if field is None or "(%)" in _norm(field):
            continue
        base = _norm(field).split("(", 1)[0].strip()
        norm_map.setdefault(base, field)
    name_col = _pick(norm_map, _NAME_KEYS)
    total_col = _pick(norm_map, _TOTAL_KEYS)
    avg_col = _pick(norm_map, _AVG_KEYS)
    count_col = _pick(norm_map, _COUNT_KEYS)
    bytes_col = _pick(norm_map, _BYTES_KEYS)
    if name_col is None or (total_col is None and avg_col is None):
        raise ValueError(
            "CSV trace needs a kernel name column and a duration column; "
            "found: " + ", ".join(str(f) for f in reader.fieldnames))
    summary_style = avg_col is not None or count_col is not None
    assumed = None

    def unit_for(col):
        nonlocal assumed
        unit = _header_unit(_norm(col))
        if unit is None:
            unit = "us" if _norm(col) == "dur" else ("ns" if summary_style else "us")
            assumed = unit
        return unit

    events = []
    for row_no, row in enumerate(reader, start=2):
        if row is None or all(v is None or str(v).strip() == ""
                               for v in row.values()):
            continue
        name = str(row.get(name_col) or "").strip()
        if not name:
            raise ValueError("CSV row %d has no kernel name" % row_no)
        count = _to_count(row[count_col]) if count_col and str(
            row.get(count_col) or "").strip() else 1
        if total_col is not None and str(row.get(total_col) or "").strip():
            total_ns = _to_ns(row[total_col], unit_for(total_col))
        elif avg_col is not None and str(row.get(avg_col) or "").strip():
            total_ns = _to_ns(row[avg_col], unit_for(avg_col)) * count
        else:
            raise ValueError("CSV row %d has no duration value" % row_no)
        moved = None
        if bytes_col is not None and str(row.get(bytes_col) or "").strip():
            moved = _to_bytes(row[bytes_col])
        events.append(dict(name=name, total_ns=float(total_ns), count=count,
                           bytes_moved=moved))
        if len(events) > MAX_EVENTS:
            raise ValueError("trace has more than %d events" % MAX_EVENTS)
    return events, assumed


def _json_duration_ns(item, norm_map, chrome):
    """Resolve one JSON kernel duration to nanoseconds, or None if absent."""
    for key, unit in (("duration ns", "ns"), ("total ns", "ns"),
                      ("time ns", "ns"), ("ns", "ns"),
                      ("duration us", "us"), ("total us", "us"),
                      ("time us", "us"), ("us", "us"), ("µs", "us"),
                      ("duration ms", "ms"), ("total ms", "ms"),
                      ("time ms", "ms"), ("ms", "ms"),
                      ("duration s", "s"), ("total s", "s"), ("s", "s")):
        if key in norm_map and norm_map[key] not in (None, ""):
            return _to_ns(norm_map[key], unit), None
    if chrome and "dur" in norm_map and norm_map["dur"] not in (None, ""):
        return _to_ns(norm_map["dur"], "us"), None
    for key in ("total duration", "total time", "gpu duration",
                "kernel duration", "duration", "time", "elapsed", "dur"):
        if key in norm_map and norm_map[key] not in (None, ""):
            unit = _norm(item.get("unit") or item.get("units") or "")
            unit = {"ns": "ns", "us": "us", "µs": "us", "ms": "ms",
                    "s": "s"}.get(unit)
            if unit is None:
                return _to_ns(norm_map[key], "us"), "us"
            return _to_ns(norm_map[key], unit), None
    return None, None


def _events_from_json(text):
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("trace file is not valid JSON") from exc
    chrome = False
    if isinstance(data, dict) and isinstance(data.get("traceEvents"), list):
        items, chrome = data["traceEvents"], True
    elif isinstance(data, dict) and isinstance(data.get("kernels"), list):
        items = data["kernels"]
    elif isinstance(data, dict) and isinstance(data.get("events"), list):
        items = data["events"]
    elif isinstance(data, dict) and any(_norm(k) in _NAME_KEYS for k in data):
        items = [data]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("JSON trace must be a list, a kernel object, or an "
                         "object with traceEvents/kernels/events")
    if len(items) > MAX_EVENTS:
        raise ValueError("trace has more than %d events" % MAX_EVENTS)
    events, assumed = [], None
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError("JSON trace entry %d is not an object" % index)
        item_chrome = chrome or "ph" in item
        if item_chrome and item.get("ph") not in (None, "X"):
            continue
        norm_map = {}
        for key, value in item.items():
            norm_map.setdefault(_norm(key), value)
        name = _pick(norm_map, _NAME_KEYS)
        if name is None or str(name).strip() == "":
            raise ValueError("JSON trace entry %d has no kernel name" % index)
        total_ns, item_assumed = _json_duration_ns(item, norm_map, item_chrome)
        count = 1
        raw_count = _pick(norm_map, _COUNT_KEYS)
        if raw_count not in (None, ""):
            count = _to_count(raw_count)
        if total_ns is None:
            avg = _pick(norm_map, _AVG_KEYS)
            if avg in (None, ""):
                if item_chrome:
                    continue
                raise ValueError("JSON trace entry %d has no duration" % index)
            total_ns, item_assumed = _to_ns(avg, "us") * count, "us"
        assumed = assumed or item_assumed
        raw_bytes = _pick(norm_map, _BYTES_KEYS)
        moved = _to_bytes(raw_bytes) if raw_bytes not in (None, "") else None
        events.append(dict(name=str(name).strip(), total_ns=float(total_ns),
                           count=count, bytes_moved=moved))
    return events, assumed


def _read_events(path):
    """Read a trace file once. Returns (events, meta) with no path stored."""
    raw = _read_trace_bytes(path)
    suffix = Path(path).suffix.lower()
    head = raw.lstrip()[:1]
    if suffix == ".json" or (suffix not in (".csv", ".tsv")
                             and head in (b"{", b"[")):
        fmt = "json"
        events, assumed = _events_from_json(_decode(raw))
    else:
        fmt = "csv"
        events, assumed = _events_from_csv(_decode(raw))
    if not events:
        raise ValueError("no kernel events found in trace")
    return events, dict(source_format=fmt,
                        trace_name=Path(path).name,
                        trace_sha256=hashlib.sha256(raw).hexdigest(),
                        duration_unit_assumed=assumed)


def _aggregate(events):
    grouped = {}
    for event in events:
        slot = grouped.setdefault(event["name"], dict(
            name=event["name"], total_ns=0.0, count=0, bytes_moved=0,
            _bytes_complete=True))
        slot["total_ns"] += float(event["total_ns"])
        slot["count"] += int(event["count"])
        if event["bytes_moved"] is None:
            slot["_bytes_complete"] = False
        else:
            slot["bytes_moved"] += int(event["bytes_moved"])
    kernels = []
    for slot in grouped.values():
        kernels.append(dict(
            name=slot["name"], total_ns=slot["total_ns"],
            count=slot["count"],
            bytes_moved=slot["bytes_moved"] if slot["_bytes_complete"] else None))
    kernels.sort(key=lambda k: (-k["total_ns"], k["name"]))
    return kernels


def parse_trace_events(path):
    """Return raw kernel events in file order: name, total_ns, count, bytes_moved."""
    events, _meta = _read_events(path)
    return [dict(e) for e in events]


def parse_trace(path):
    """Return kernels aggregated by name, slowest first.

    Each record is {name, total_ns, count, bytes_moved}; bytes_moved is
    None when any contributing row lacked a byte count.
    """
    events, _meta = _read_events(path)
    return _aggregate(events)


def effective_bandwidth_gb_s(bytes_moved, total_ns):
    """Decimal GB/s over kernel time, or None when it cannot be computed."""
    if bytes_moved is None:
        return None
    if isinstance(bytes_moved, bool) or not isinstance(
            bytes_moved, (int, float)) or not math.isfinite(bytes_moved) \
            or bytes_moved < 0:
        raise ValueError("bytes_moved must be a finite non-negative number")
    if total_ns is None or not math.isfinite(total_ns) or total_ns <= 0:
        return None
    return float(bytes_moved) / float(total_ns)


def top_kernels(kernels, n=DEFAULT_TOP):
    """Slowest n kernels by total time; ties break by name for determinism."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("top count must be a positive integer")
    ordered = sorted(kernels, key=lambda k: (-float(k["total_ns"]), str(k["name"])))
    total_ns = sum(float(k["total_ns"]) for k in ordered)
    rows = []
    for rank, kernel in enumerate(ordered[:n], start=1):
        kernel_ns = float(kernel["total_ns"])
        count = int(kernel["count"])
        rows.append(dict(
            rank=rank, name=str(kernel["name"]), total_ns=kernel_ns,
            total_us=kernel_ns / 1_000.0, total_ms=kernel_ns / 1_000_000.0,
            share_pct=100.0 * kernel_ns / total_ns if total_ns > 0 else 0.0,
            count=count,
            avg_ns=kernel_ns / count if count > 0 else None,
            bandwidth_gb_s=effective_bandwidth_gb_s(
                kernel.get("bytes_moved"), kernel_ns)))
    return rows


def summarize_kernels(kernels, top_n=DEFAULT_TOP, bytes_moved=None):
    """Summarise aggregated kernel records (see parse_trace for the shape)."""
    total_ns = float(sum(float(k["total_ns"]) for k in kernels))
    event_count = int(sum(int(k["count"]) for k in kernels))
    if bytes_moved is not None:
        total_bytes = _to_bytes(bytes_moved)
    elif kernels and all(k.get("bytes_moved") is not None for k in kernels):
        total_bytes = int(sum(int(k["bytes_moved"]) for k in kernels))
    else:
        total_bytes = None
    top = top_kernels(kernels, top_n)
    return dict(
        kernel_count=len(kernels), event_count=event_count,
        total_ns=total_ns, total_us=total_ns / 1_000.0,
        total_ms=total_ns / 1_000_000.0, total_s=total_ns / 1_000_000_000.0,
        bytes_moved=total_bytes,
        bandwidth_gb_s=effective_bandwidth_gb_s(total_bytes, total_ns),
        top=top, top5=top_kernels(kernels, 5),
        kernels=[dict(name=str(k["name"]), total_ns=float(k["total_ns"]),
                      count=int(k["count"]),
                      bytes_moved=k.get("bytes_moved")) for k in kernels])


def summarize_trace(path, top_n=DEFAULT_TOP, bytes_moved=None):
    """Parse a trace file and summarise it without storing any path."""
    events, meta = _read_events(path)
    summary = summarize_kernels(_aggregate(events), top_n=top_n,
                                bytes_moved=bytes_moved)
    summary.update(meta)
    return summary


def _unwrap_values(values):
    if isinstance(values, dict):
        for key in _VALUE_KEYS:
            if key in values:
                return values[key]
        raise ValueError("values object needs one of: " + ", ".join(_VALUE_KEYS))
    return values


def _flatten(values, out, depth=0):
    if depth > 32:
        raise ValueError("values nested too deeply")
    if isinstance(values, (list, tuple)):
        for item in values:
            _flatten(item, out, depth + 1)
            if len(out) > MAX_VALUES:
                raise ValueError("too many values to compare")
    else:
        out.append(values)


def parity_check(expected, actual, atol=1e-5, rtol=1e-5):
    """Compare reference and candidate outputs element by element.

    Numbers pass when |actual - expected| <= atol + rtol * |expected|;
    other values (tokens, strings) must match exactly. A dict holding one
    of tokens/values/output/ids/result is unwrapped. Returns a result
    dict; passed is True only when every checked value passes and at
    least one value was checked.
    """
    if not (math.isfinite(atol) and math.isfinite(rtol)) or atol < 0 or rtol < 0:
        raise ValueError("tolerances must be finite and non-negative")
    exp, act = [], []
    _flatten(_unwrap_values(expected), exp)
    _flatten(_unwrap_values(actual), act)
    mismatches = nonfinite = 0
    exact = len(exp) == len(act)
    max_diff = 0.0
    total_diff = 0.0
    numeric = 0
    for want, got in zip(exp, act):
        both_num = (isinstance(want, (int, float)) and not isinstance(want, bool)
                    and isinstance(got, (int, float))
                    and not isinstance(got, bool))
        if both_num:
            numeric += 1
            if got != want:
                exact = False
            if not (math.isfinite(want) and math.isfinite(got)):
                nonfinite += 1
                mismatches += 1
                continue
            diff = abs(float(got) - float(want))
            max_diff = max(max_diff, diff)
            total_diff += diff
            if diff > atol + rtol * abs(float(want)):
                mismatches += 1
        else:
            numeric_pair = (isinstance(want, (int, float))
                            and not isinstance(want, bool)
                            and isinstance(got, (int, float))
                            and not isinstance(got, bool))
            if got != want or (type(got) is not type(want)
                               and not numeric_pair):
                exact = False
                mismatches += 1
    if len(exp) != len(act):
        mismatches += abs(len(exp) - len(act))
        exact = False
    checked = min(len(exp), len(act))
    return dict(
        passed=checked > 0 and mismatches == 0 and nonfinite == 0,
        exact_match=exact and checked > 0, checked=checked, numeric=numeric,
        mismatches=mismatches, nonfinite=nonfinite,
        max_abs_diff=max_diff if numeric else None,
        mean_abs_diff=total_diff / numeric if numeric else None,
        atol=float(atol), rtol=float(rtol),
        length_expected=len(exp), length_actual=len(act))


def _parity_status(parity):
    if parity is None:
        return "missing"
    if not isinstance(parity, dict) or "passed" not in parity:
        raise ValueError("parity must be a parity_check result or None")
    if parity.get("checked", 0) == 0:
        return "failed"
    return "passed" if parity["passed"] else "failed"


def _check_gate_params(min_pairs, min_gain_pct, max_drift_pct):
    if isinstance(min_pairs, bool) or not isinstance(min_pairs, int) \
            or min_pairs < 1:
        raise ValueError("min_pairs must be a positive integer")
    for name, value in (("min_gain_pct", min_gain_pct),
                        ("max_drift_pct", max_drift_pct)):
        if not isinstance(value, (int, float)) or isinstance(value, bool) \
                or not math.isfinite(value) or value < 0:
            raise ValueError("%s must be finite and non-negative" % name)


def paired_gate(baseline_times, candidate_times, parity=None, *,
                min_pairs=3, min_gain_pct=5.0, max_drift_pct=15.0):
    """Gate paired baseline/candidate times (same order = paired runs).

    Verdicts: incomplete, parity-fail, invalid, noisy, screen-only, or
    candidate. Only "candidate" sets passed=True: it needs min_pairs
    pairs, passing parity, drift within max_drift_pct on both arms, and
    every pair at least min_gain_pct faster (gain = 100*(base/cand - 1)).
    Missing parity evidence caps the verdict at "screen-only".
    """
    _check_gate_params(min_pairs, min_gain_pct, max_drift_pct)
    status = _parity_status(parity)
    try:
        base = [float(t) for t in baseline_times]
        cand = [float(t) for t in candidate_times]
    except (TypeError, ValueError) as exc:
        raise ValueError("times must be numbers") from exc
    common = dict(pairs=len(base), parity=status,
                  min_pairs=min_pairs, min_gain_pct_required=float(min_gain_pct),
                  max_drift_pct_allowed=float(max_drift_pct))
    if len(base) != len(cand) or len(base) < min_pairs:
        return dict(verdict="incomplete", passed=False,
                    reasons=["need at least %d paired times on both sides"
                             % min_pairs], **common)
    if status == "failed":
        return dict(verdict="parity-fail", passed=False,
                    reasons=["output parity did not pass"], **common)
    if any(not math.isfinite(t) or t <= 0 for t in base + cand):
        return dict(verdict="invalid", passed=False,
                    reasons=["times must be finite and positive"], **common)
    gains = [100.0 * (b / c - 1.0) for b, c in zip(base, cand)]
    reductions = [100.0 * (1.0 - c / b) for b, c in zip(base, cand)]
    drift = max(100.0 * (max(s) / min(s) - 1.0) for s in (base, cand))
    result = dict(
        paired_gain_pct=gains, paired_time_reduction_pct=reductions,
        median_gain_pct=statistics.median(gains),
        worst_gain_pct=min(gains), best_gain_pct=max(gains),
        mean_baseline=statistics.fmean(base),
        mean_candidate=statistics.fmean(cand),
        median_baseline=statistics.median(base),
        median_candidate=statistics.median(cand),
        drift_pct=drift, **common)
    if drift > max_drift_pct:
        return dict(verdict="noisy", passed=False,
                    reasons=["within-arm drift %.2f%% exceeds %.2f%%"
                             % (drift, max_drift_pct)], **result)
    if status == "missing":
        return dict(verdict="screen-only", passed=False,
                    reasons=["no parity evidence supplied"], **result)
    if min(gains) < min_gain_pct:
        return dict(verdict="screen-only", passed=False,
                    reasons=["worst pair gain %.2f%% is below %.2f%%"
                             % (min(gains), min_gain_pct)], **result)
    return dict(verdict="candidate", passed=True, reasons=[], **result)


def verify_pair(baseline_summary, candidate_summary, parity=None, *,
                min_gain_pct=5.0):
    """Screen two summaries by total kernel time. Never certifies candidate.

    A single aggregate pair carries no drift or pairing evidence, so the
    verdict caps at "screen-only" (or "no-gain"/"parity-fail"/"invalid").
    """
    if not isinstance(min_gain_pct, (int, float)) \
            or isinstance(min_gain_pct, bool) \
            or not math.isfinite(min_gain_pct) or min_gain_pct < 0:
        raise ValueError("min_gain_pct must be finite and non-negative")
    status = _parity_status(parity)
    base = float(baseline_summary["total_ns"])
    cand = float(candidate_summary["total_ns"])
    common = dict(basis="totals", parity=status,
                  min_gain_pct_required=float(min_gain_pct))
    if status == "failed":
        return dict(verdict="parity-fail", passed=False,
                    reasons=["output parity did not pass"], **common)
    if not (math.isfinite(base) and math.isfinite(cand)) or base <= 0 or cand <= 0:
        return dict(verdict="invalid", passed=False,
                    reasons=["trace totals must be positive"], **common)
    gain = 100.0 * (base / cand - 1.0)
    result = dict(verdict="screen-only", passed=False, gain_pct=gain,
                  time_reduction_pct=100.0 * (1.0 - cand / base), **common)
    if status == "missing":
        result["reasons"] = ["no parity evidence supplied"]
    elif gain < min_gain_pct:
        result.update(verdict="no-gain",
                      reasons=["total gain %.2f%% is below %.2f%%"
                               % (gain, min_gain_pct)])
    else:
        result["reasons"] = ["aggregate totals only; collect paired runs "
                             "to certify a candidate"]
    return result


def _summarize_events(events, meta, top_n, bytes_moved):
    summary = summarize_kernels(_aggregate(events), top_n=top_n,
                                bytes_moved=bytes_moved)
    summary.update(meta)
    return summary


def verify_traces(baseline_path, candidate_path, parity=None, *,
                  kernel=None, min_pairs=3, min_gain_pct=5.0,
                  max_drift_pct=15.0, top_n=DEFAULT_TOP,
                  baseline_bytes=None, candidate_bytes=None,
                  label="", now=None):
    """Verify a baseline/candidate trace pair and build a receipt dict.

    Pairing uses per-event rows in file order: the named kernel when
    kernel is given, else all events when both name sequences match.
    Without a trustworthy pairing, the gate falls back to totals.
    """
    base_events, base_meta = _read_events(baseline_path)
    cand_events, cand_meta = _read_events(candidate_path)
    _check_gate_params(min_pairs, min_gain_pct, max_drift_pct)
    baseline = _summarize_events(base_events, base_meta, top_n, baseline_bytes)
    candidate = _summarize_events(cand_events, cand_meta, top_n, candidate_bytes)
    if kernel is not None:
        base_times = [e["total_ns"] for e in base_events if e["name"] == kernel]
        cand_times = [e["total_ns"] for e in cand_events if e["name"] == kernel]
        paired = len(base_times) == len(cand_times) and len(base_times) > 0
    elif [e["name"] for e in base_events] == [e["name"] for e in cand_events]:
        base_times = [e["total_ns"] for e in base_events]
        cand_times = [e["total_ns"] for e in cand_events]
        paired = True
    else:
        paired = False
    if paired:
        gate = paired_gate(base_times, cand_times, parity,
                           min_pairs=min_pairs, min_gain_pct=min_gain_pct,
                           max_drift_pct=max_drift_pct)
    else:
        gate = verify_pair(baseline, candidate, parity,
                           min_gain_pct=min_gain_pct)
    return dict(schema=SCHEMA, at=float(time.time() if now is None else now),
                label=str(label), baseline=baseline, candidate=candidate,
                parity=parity, gate=gate, verdict=gate["verdict"])


def load_values(path):
    """Load a JSON values file for parity (list, or tokens/values wrapper)."""
    raw = _read_trace_bytes(path)
    try:
        data = json.loads(_decode(raw))
    except json.JSONDecodeError as exc:
        raise ValueError("values file is not valid JSON") from exc
    return _unwrap_values(data)


def _check_receipt(receipt):
    if not isinstance(receipt, dict) or receipt.get("schema") != SCHEMA:
        raise ValueError("not a %s receipt" % SCHEMA)
    for key in ("at", "label", "baseline", "candidate", "parity", "gate",
                "verdict"):
        if key not in receipt:
            raise ValueError("receipt is missing %r" % key)


def save_receipt(path, receipt):
    """Write a receipt JSON file. Refuses to overwrite an existing file."""
    _check_receipt(receipt)
    target = Path(path)
    try:
        with target.open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, indent=2, sort_keys=True)
            handle.write("\n")
    except FileExistsError as exc:
        raise ValueError("receipt already exists: %s" % target.name) from exc
    return target


def load_receipt(path):
    """Load and validate a receipt written by save_receipt."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError("receipt file is not valid JSON") from exc
    _check_receipt(data)
    return data


def record_iteration(baseline_path, candidate_path, receipt_path, **kwargs):
    """Verify a trace pair, persist its receipt, and return the receipt."""
    receipt = verify_traces(baseline_path, candidate_path, **kwargs)
    save_receipt(receipt_path, receipt)
    return receipt


def _print_summary(summary):
    print("%s (%s, %d kernels, %d events)" % (
        summary.get("trace_name", "?"), summary.get("source_format", "?"),
        summary["kernel_count"], summary["event_count"]))
    print("total %.3f ms" % summary["total_ms"])
    if summary.get("bandwidth_gb_s") is not None:
        print("effective bandwidth %.2f GB/s over %.9f bytes moved" % (
            summary["bandwidth_gb_s"], summary["bytes_moved"]))
    if summary.get("duration_unit_assumed"):
        print("note: durations assumed to be %s (no unit in trace)"
              % summary["duration_unit_assumed"])
    for row in summary["top"]:
        line = "%2d. %s  %.3f ms  %.1f%%  n=%d" % (
            row["rank"], row["name"], row["total_ms"], row["share_pct"],
            row["count"])
        if row["bandwidth_gb_s"] is not None:
            line += "  %.2f GB/s" % row["bandwidth_gb_s"]
        print(line)


def _print_receipt(receipt):
    print("verdict: %s" % receipt["verdict"])
    if receipt.get("label"):
        print("label: %s" % receipt["label"])
    for side in ("baseline", "candidate"):
        summary = receipt.get(side)
        if summary:
            print("%s: %s  %.3f ms" % (side, summary.get("trace_name", "?"),
                                      summary["total_ms"]))
    gate = receipt.get("gate") or {}
    if "median_gain_pct" in gate:
        print("paired gain median %.2f%%, worst %.2f%%, drift %.2f%%" % (
            gate["median_gain_pct"], gate["worst_gain_pct"], gate["drift_pct"]))
    elif "gain_pct" in gate:
        print("total gain %.2f%%" % gate["gain_pct"])
    if receipt.get("parity") is not None:
        print("parity: %s (%d checked, %d mismatches)" % (
            "passed" if receipt["parity"]["passed"] else "failed",
            receipt["parity"]["checked"], receipt["parity"]["mismatches"]))
    for reason in gate.get("reasons", []):
        print("note: %s" % reason)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="baseline trace (CSV or JSON)")
    parser.add_argument("candidate", type=Path, nargs="?", default=None,
                        help="candidate trace for paired verification")
    parser.add_argument("--json", action="store_true",
                        help="print machine-readable JSON")
    parser.add_argument("--top", type=int, default=DEFAULT_TOP,
                        help="kernels listed per summary (default 5)")
    parser.add_argument("--bytes", type=int, default=None, dest="baseline_bytes",
                        help="bytes moved for the (baseline) trace")
    parser.add_argument("--candidate-bytes", type=int, default=None,
                        help="bytes moved for the candidate trace")
    parser.add_argument("--kernel", default=None,
                        help="pair events of this kernel only")
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--min-pairs", type=int, default=3)
    parser.add_argument("--min-gain-pct", type=float, default=5.0)
    parser.add_argument("--max-drift-pct", type=float, default=15.0)
    parser.add_argument("--baseline-values", type=Path, default=None,
                        help="JSON baseline outputs for the parity check")
    parser.add_argument("--candidate-values", type=Path, default=None,
                        help="JSON candidate outputs for the parity check")
    parser.add_argument("--label", default="")
    parser.add_argument("--receipt", type=Path, default=None,
                        help="write the iteration receipt to this new file")
    args = parser.parse_args(argv)
    if bool(args.baseline_values) != bool(args.candidate_values):
        parser.error("--baseline-values and --candidate-values go together")
    if args.candidate is None and (args.baseline_values or args.kernel
                                   or args.candidate_bytes is not None):
        parser.error("values, --kernel and --candidate-bytes need a candidate trace")
    try:
        if args.candidate is None:
            summary = summarize_trace(args.trace, top_n=args.top,
                                      bytes_moved=args.baseline_bytes)
            payload = summary
            receipt = None
            if args.receipt is not None:
                receipt = dict(schema=SCHEMA, at=float(time.time()), label=args.label,
                               baseline=summary, candidate=None, parity=None,
                               gate=None, verdict="profile-only")
        else:
            parity = None
            if args.baseline_values is not None:
                parity = parity_check(load_values(args.baseline_values),
                                      load_values(args.candidate_values),
                                      atol=args.atol, rtol=args.rtol)
            receipt = verify_traces(
                args.trace, args.candidate, parity, kernel=args.kernel,
                min_pairs=args.min_pairs, min_gain_pct=args.min_gain_pct,
                max_drift_pct=args.max_drift_pct, top_n=args.top,
                baseline_bytes=args.baseline_bytes,
                candidate_bytes=args.candidate_bytes, label=args.label)
            payload = receipt
        if args.receipt is not None:
            save_receipt(args.receipt, receipt)
            payload = dict(payload, receipt_name=args.receipt.name)
    except (OSError, ValueError, csv.Error) as exc:
        message = {"error": str(exc)}
        if args.json:
            print(json.dumps(message, indent=2), file=sys.stderr)
        else:
            print("error: %s" % exc, file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    elif args.candidate is None:
        _print_summary(payload)
    else:
        _print_receipt(payload)
    if args.candidate is None:
        return 0
    return 0 if (payload.get("gate") or {}).get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
