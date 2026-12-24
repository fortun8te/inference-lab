#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Power telemetry, power-limit sweeps and Pareto analysis for local inference.

Standard library only. Portable across macOS (Apple Silicon) and
Windows/WSL/Linux with NVIDIA GPUs. Nothing here needs a network, a cloud
account, a model download, or a system service.

Telemetry
---------
``sample_power(machine)`` is a context manager. It yields a dict that is
filled in (updated in place) when the block exits, so the same dict object
the caller holds ends up with the summary:

    with sample_power("mac") as tele:
        run_workload()
    tele["W_avg"], tele["peak_temp_C"], tele["samples"], ...

Summaries always carry ``machine``, ``source``, ``samples``, ``duration_s``,
``W_avg``, ``W_min``, ``W_max``, ``peak_temp_C`` and ``temp_C_avg`` (values
are ``None`` when no sample reported them, never fabricated), plus
``energy_J``/``energy_Wh`` when at least two timed power samples exist and
an ``errors`` list describing sampler problems. Sampling runs on a daemon
thread and sampler failures are recorded, never raised into the measured
block; an exception in the block still updates the dict and propagates.

Machines: ``"mac"``/``"darwin"`` use ``powermetrics`` with a bounded sample
count (noninteractive, one short call per poll); ``"windows"``, ``"wsl"``,
``"linux"`` and ``"nvidia"`` use ``nvidia-smi`` CSV queries; ``"fixture"``
never touches hardware and needs an injected ``sampler`` callable (used by
tests). A callable may be passed as ``machine`` directly as the sampler.
``powermetrics`` may require administrator rights for some samplers on
macOS; if the tool is missing or refuses, that is recorded in ``errors``.

Sweep CLI
---------
    python3 power.py sweep CONFIG [--execute] [--output RECEIPT.json]
                                  [--plot FRONTIER.svg] [--daily-w W] [--max-w W]

The config is a trusted local JSON document (never fetched, never
downloaded), shaped like::

    {"adapter": "/absolute/path/to/measure" or ["python3", "/path/measure.py"],
     "machine": "mac" | "windows" | "wsl" | "linux" | "fixture",
     "limits_w": [30, 50, 80],
     "supported_limits_w": {"min_w": 10, "max_w": 150},
     "daily_limit_w": 50, "max_limit_w": 150,
     "get_limit": ["..."], "set_limit": ["...", "{limit_w}"],
     "restore_limit": ["..."], "workload": {...}, "timeout_s": 120}

``supported_limits_w`` is either a range object (``min_w``/``max_w``) or a
list of the exact discrete limits the hardware accepts. A top-level
``min_limit_w`` together with ``max_limit_w`` also forms a range (a lone
``max_limit_w`` is only the daily-vs-max pick, not a declaration).
Alternatively declare
``probe_limits`` argv (trusted, run only with ``--execute``) returning the
range as JSON. ``--execute`` refuses to run unless every candidate limit is
validated against hardware-supported limits known before execution.

Without ``--execute`` the sweep is a plan only: the adapter, probe and any
limit commands are never run. If the config carries trusted fixture
``results`` (``limit_w``, ``throughput_tok_s``, ``W_avg``, ``peak_temp_C``),
the Pareto frontier, daily-vs-max comparison and SVG plot are computed
from them offline.

With ``--execute`` each validated limit is applied via ``set_limit`` (the
``{limit_w}`` placeholder is substituted, or JSON is sent on stdin when
there is no placeholder), the adapter is measured under ``sample_power``,
and the original limit -- read first via ``get_limit`` -- is restored in a
``finally`` block, on adapter errors, and from SIGINT/SIGTERM handlers.
The adapter receives one JSON object on stdin (``limit_w``, ``machine``,
``workload``) and must print one JSON object on stdout containing
``throughput_tok_s`` (aliases ``tok_s``/``tokens_per_s``/``throughput``)
and optionally ``W_avg`` and ``peak_temp_C``. Measured telemetry replaces
adapter-reported power when samples were collected.

Exit codes: 0 = plan or sweep completed; 2 = bad config, unvalidated
limit, adapter failure, or unreadable input; 130 = interrupted.
"""
import argparse
import json
import math
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import xml.sax.saxutils
from pathlib import Path

__all__ = [
    "SCHEMA", "sample_power", "normalize_machine", "detect_machine",
    "parse_nvidia_smi", "parse_nvidia_smi_output", "parse_powermetrics",
    "parse_powermetrics_output", "summarize_samples",
    "pareto_frontier", "compare_daily_vs_max", "daily_vs_max",
    "parse_supported_limits", "validate_limits", "validate_limit",
    "PowerLimitGuard", "power_limit", "run_sweep", "sweep",
    "render_svg_plot", "render_svg", "write_svg_plot", "main",
]

SCHEMA = "inference-lab.power.sweep/v1"
DEFAULT_INTERVAL_S = 1.0
MAX_LIMITS = 50
MAX_RESULTS = 500

_MAC_ALIASES = {"mac", "macos", "darwin", "apple", "apple-silicon", "metal"}
_NVIDIA_ALIASES = {"windows", "win32", "win", "wsl", "linux", "nvidia",
                   "cuda", "gpu", "pc", "desktop"}
_FIXTURE_ALIASES = {"fixture", "fake", "test", "mock", "simulated"}


def normalize_machine(machine):
    """Map a machine alias to 'mac', 'nvidia' or 'fixture'."""
    if callable(machine):
        return "fixture"
    if machine is None:
        return detect_machine()
    key = str(machine).strip().lower().replace("_", "-")
    if key in _MAC_ALIASES:
        return "mac"
    if key in _NVIDIA_ALIASES:
        return "nvidia"
    if key in _FIXTURE_ALIASES:
        return "fixture"
    raise ValueError("unknown machine %r (use mac, windows, wsl, linux or fixture)"
                     % (machine,))


def detect_machine(platform=None):
    """Best-effort machine kind for the host platform."""
    name = sys.platform if platform is None else platform
    if name == "darwin":
        return "mac"
    if name in ("win32", "linux", "linux2"):
        return "nvidia"
    raise ValueError("cannot detect a supported machine for platform %r" % (name,))


def _float_or_none(text):
    token = str(text).strip()
    if not token or token.upper() in ("[N/A]", "N/A", "NA", "NONE", "-"):
        return None
    try:
        value = float(token)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_nvidia_smi_output(text):
    """Parse one ``nvidia-smi --query-gpu=power.draw,temperature.gpu,...`` poll.

    Returns a sample dict with ``power_w``, ``temp_c``, ``util_pct`` and
    ``mem_used_mib`` (``None`` where the driver reported ``[N/A]``). With
    several GPUs, power and memory are summed, temperature is the maximum
    and utilisation is the mean. Empty input gives an all-``None`` sample.
    """
    rows = []
    for line in str(text).splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) < 2 or not cells[0]:
            continue
        rows.append([_float_or_none(c) for c in cells])
    if not rows:
        return dict(power_w=None, temp_c=None, util_pct=None, mem_used_mib=None)

    def column(index):
        return [row[index] for row in rows if len(row) > index and row[index] is not None]

    def total(index):
        values = column(index)
        return sum(values) if values else None

    temps = column(1)
    utils = column(2)
    return dict(
        power_w=total(0),
        temp_c=max(temps) if temps else None,
        util_pct=statistics.fmean(utils) if utils else None,
        mem_used_mib=total(3),
        graphics_mhz=total(4),memory_mhz=total(5),
    )


parse_nvidia_smi = parse_nvidia_smi_output

_GPU_POWER_RE = re.compile(r"GPU power:\s*([0-9]+(?:\.[0-9]+)?)\s*mW", re.I)
_COMBINED_POWER_RE = re.compile(r"Combined power:\s*([0-9]+(?:\.[0-9]+)?)\s*mW", re.I)
_CPU_POWER_RE = re.compile(r"CPU power:\s*([0-9]+(?:\.[0-9]+)?)\s*mW", re.I)
_TEMP_RE = re.compile(
    r"(?:GPU(?: die)? temp(?:erature)?|die temp(?:erature)?|temperature)\s*[:=]\s*"
    r"([0-9]+(?:\.[0-9]+)?)\s*(?:°\s*)?C\b", re.I)


def parse_powermetrics_output(text):
    """Parse one noninteractive ``powermetrics`` block.

    ``power_w`` is GPU power in watts when reported, else combined
    (CPU+GPU) power. ``temp_c`` is ``None`` unless the output explicitly
    carries a temperature line; powermetrics alone does not fabricate one.
    """
    body = str(text)
    gpu = _GPU_POWER_RE.search(body)
    if gpu:
        power_w = float(gpu.group(1)) / 1000.0
    else:
        combined = _COMBINED_POWER_RE.search(body)
        cpu = _CPU_POWER_RE.search(body)
        if combined:
            power_w = float(combined.group(1)) / 1000.0
        elif cpu:
            power_w = float(cpu.group(1)) / 1000.0
        else:
            power_w = None
    temps = [float(m.group(1)) for m in _TEMP_RE.finditer(body)]
    return dict(power_w=power_w, temp_c=max(temps) if temps else None,
                util_pct=None, mem_used_mib=None)


parse_powermetrics = parse_powermetrics_output


def _normalize_sample(raw):
    """Accept sampler dicts under any of the public key spellings."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("sampler sample must be a dict or None")

    def pick(*keys):
        for key in keys:
            if key in raw and raw[key] is not None:
                value = raw[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    value = _float_or_none(value)
                if value is not None and not math.isfinite(value):
                    return None
                return value
        return None

    return dict(
        power_w=pick("power_w", "W", "power", "watts", "W_avg"),
        temp_c=pick("temp_c", "temperature_c", "temp_C", "peak_temp_C", "temperature"),
        util_pct=pick("util_pct", "utilization_pct", "utilization", "gpu_util_pct"),
        graphics_mhz=pick("graphics_mhz"),memory_mhz=pick("memory_mhz"),
        mem_used_mib=pick("mem_used_mib", "memory_mib", "mem_mib", "memory_used_mib"),
    )


def summarize_samples(samples, machine="fixture", source="fixture",
                      duration_s=0.0, errors=()):
    """Reduce timed samples ``(t, sample)`` to the public telemetry dict."""
    rows = [(float(t), s) for t, s in samples]
    powers = [(t, s["power_w"]) for t, s in rows if s.get("power_w") is not None]
    temps = [s["temp_c"] for _, s in rows if s.get("temp_c") is not None]
    utils = [s["util_pct"] for _, s in rows if s.get("util_pct") is not None]
    mems = [s["mem_used_mib"] for _, s in rows if s.get("mem_used_mib") is not None]
    energy_j = None
    w_avg = None
    if powers:
        if len(powers) >= 2 and powers[-1][0] > powers[0][0]:
            energy_j = 0.0
            for (t0, w0), (t1, w1) in zip(powers, powers[1:]):
                energy_j += 0.5 * (w0 + w1) * (t1 - t0)
            w_avg = energy_j / (powers[-1][0] - powers[0][0])
        else:
            w_avg = statistics.fmean(w for _, w in powers)
    result = dict(
        machine=machine, source=source, samples=len(rows),
        duration_s=float(duration_s),
        W_avg=w_avg,
        W_min=min((w for _, w in powers), default=None),
        W_max=max((w for _, w in powers), default=None),
        peak_temp_C=max(temps) if temps else None,
        temp_C_avg=statistics.fmean(temps) if temps else None,
        temp_C_min=min(temps) if temps else None,
        util_pct_avg=statistics.fmean(utils) if utils else None,
        util_pct_max=max(utils) if utils else None,
        mem_used_mib_avg=statistics.fmean(mems) if mems else None,
        mem_used_mib_max=max(mems) if mems else None,
        energy_J=energy_j,
        energy_Wh=(energy_j / 3600.0) if energy_j is not None else None,
        errors=list(errors),
    )
    result["W_peak"] = result["W_max"]
    result["avg_W"] = result["W_avg"]
    for field in ("graphics_mhz","memory_mhz"):
        clocks=[v[field] for _,v in rows if v.get(field) is not None]
        if clocks:
            result[field]=statistics.median(clocks)
    result["power_w_avg"] = result["W_avg"]
    result["temp_avg_C"] = result["temp_C_avg"]
    return result


def _runner_text(result):
    if isinstance(result, str):
        return result
    if isinstance(result, (bytes, bytearray)):
        return bytes(result).decode("utf-8", "replace")
    stdout = getattr(result, "stdout", None)
    if stdout is None:
        raise ValueError("runner returned no stdout")
    if isinstance(stdout, (bytes, bytearray)):
        return bytes(stdout).decode("utf-8", "replace")
    return str(stdout)


def _default_runner(argv, timeout=None):
    proc = subprocess.run(list(argv), capture_output=True, text=True,
                          timeout=timeout, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError("%s exited %d: %s" % (argv[0], proc.returncode, detail[:300]))
    return proc.stdout


def _nvidia_argv():
    return ["nvidia-smi",
            "--query-gpu=power.draw,temperature.gpu,utilization.gpu,memory.used,clocks.gr,clocks.mem",
            "--format=csv,noheader,nounits"]


def _powermetrics_argv(interval_s):
    binary = shutil.which("powermetrics") or "/usr/bin/powermetrics"
    interval_ms = max(1, int(round(interval_s * 1000)))
    # Bounded count (-n 1) per poll keeps every invocation noninteractive.
    return [binary, "-n", "1", "-i", str(interval_ms),
            "--samplers", "gpu_power,cpu_power", "--show-usage"]


def _make_sampler(kind, sampler, runner, interval_s, sample_timeout_s, errors):
    run = runner or _default_runner
    if sampler is not None:
        def call_sampler():
            return _normalize_sample(sampler())
        return call_sampler, "fixture"
    if kind == "nvidia":
        def call_nvidia():
            return parse_nvidia_smi_output(_runner_text(run(_nvidia_argv(), sample_timeout_s)))
        return call_nvidia, "nvidia-smi"
    if kind == "mac":
        def call_mac():
            return parse_powermetrics_output(
                _runner_text(run(_powermetrics_argv(interval_s), sample_timeout_s)))
        return call_mac, "powermetrics"
    errors.append("fixture machine needs an injected sampler callable")

    def call_fixture():
        return None
    return call_fixture, "fixture"


class _PowerSampler:
    """Context manager behind sample_power; also usable directly."""

    def __init__(self, machine, sampler=None, runner=None,
                 interval_s=DEFAULT_INTERVAL_S, sample_timeout_s=5.0,
                 clock=time.perf_counter):
        if callable(machine) and sampler is None:
            sampler, machine = machine, "fixture"
        self.machine = normalize_machine(machine)
        if (isinstance(interval_s, bool) or not isinstance(interval_s, (int, float))
                or not math.isfinite(interval_s) or interval_s <= 0):
            raise ValueError("interval_s must be a positive finite number")
        if (isinstance(sample_timeout_s, bool)
                or not isinstance(sample_timeout_s, (int, float))
                or not math.isfinite(sample_timeout_s) or sample_timeout_s <= 0):
            raise ValueError("sample_timeout_s must be a positive finite number")
        self.interval_s = float(interval_s)
        self.sample_timeout_s = float(sample_timeout_s)
        self.clock = clock
        self.errors = []
        self._sampler, self.source = _make_sampler(
            self.machine, sampler, runner, self.interval_s,
            self.sample_timeout_s, self.errors)
        self._samples = []
        self._stop = threading.Event()
        self._thread = None
        self._start = None
        self.stats = dict(machine=self.machine, source=self.source, samples=0,
                          duration_s=0.0, W_avg=None, peak_temp_C=None, errors=self.errors)

    def _poll_once(self):
        try:
            sample = self._sampler()
        except StopIteration:
            self._stop.set()
            return
        except Exception as exc:  # recorded, never raised into measured code
            message = "%s: %s" % (type(exc).__name__, exc)
            if message not in self.errors:
                self.errors.append(message)
            return
        if sample is not None:
            self._samples.append((self.clock(), sample))

    def _run(self):
        while not self._stop.is_set():
            self._poll_once()
            if self._stop.wait(self.interval_s):
                break

    def __enter__(self):
        self._start = self.clock()
        self._thread = threading.Thread(target=self._run, name="power-sampler", daemon=True)
        self._thread.start()
        return self.stats

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.sample_timeout_s + self.interval_s))
            self._thread = None
        ended = self.clock()
        duration = max(0.0, ended - self._start) if self._start is not None else 0.0
        summary = summarize_samples(self._samples, machine=self.machine,
                                     source=self.source, duration_s=duration,
                                     errors=self.errors)
        self.stats.clear()
        self.stats.update(summary)
        return False


def sample_power(machine, sampler=None, runner=None, interval_s=DEFAULT_INTERVAL_S,
                 sample_timeout_s=5.0, clock=time.perf_counter):
    """Context manager yielding telemetry updated in place at exit.

    ``machine`` is "mac", "windows", "wsl", "linux", "nvidia" or "fixture"
    (``None`` auto-detects). ``sampler`` is an optional zero-argument
    callable returning a sample dict or ``None`` (the fixture path);
    ``runner`` is an optional ``runner(argv, timeout)`` returning text or a
    completed-process-like object (the real-machine path). See the module
    docstring for the summary keys.
    """
    return _PowerSampler(machine, sampler=sampler, runner=runner,
                         interval_s=interval_s, sample_timeout_s=sample_timeout_s,
                         clock=clock)


def _finite_number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("%s must be a finite number" % label)
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("%s must be a finite number" % label)
    return number


def _range_from_mapping(mapping):
    low = None
    high = None
    for key in ("min_w", "minimum_w", "min", "minimum", "low_w", "low",
                "min_limit_w", "minimum_limit_w"):
        if key in mapping:
            low = _finite_number(mapping[key], key)
            break
    for key in ("max_w", "maximum_w", "max", "maximum", "high_w", "high",
                "max_limit_w", "maximum_limit_w"):
        if key in mapping:
            high = _finite_number(mapping[key], key)
            break
    if low is None and high is None:
        return None
    if low is not None and low <= 0:
        raise ValueError("supported minimum limit must be positive")
    if high is not None and high <= 0:
        raise ValueError("supported maximum limit must be positive")
    if low is not None and high is not None and low > high:
        raise ValueError("supported limit range is inverted")
    return ("range", low, high)


def parse_supported_limits(source):
    """Normalise a supported-limits declaration.

    Accepts a config dict (``supported_limits_w`` in range or discrete-list
    form, or top-level ``min_limit_w``/``max_limit_w``), a range dict, a
    discrete list of allowed values, or ``None``. Returns ``None``,
    ``("range", low, high)`` (either bound may be ``None``) or
    ``("allowed", frozenset)``.
    """
    if source is None:
        return None
    if isinstance(source, tuple) and source and source[0] in ("range", "allowed"):
        return source
    if isinstance(source, dict) and ("limits_w" in source or "adapter" in source):
        # A whole config document.
        if "supported_limits_w" in source:
            return parse_supported_limits(source["supported_limits_w"])
        low = source.get("min_limit_w", source.get("minimum_limit_w"))
        high = source.get("max_limit_w", source.get("maximum_limit_w"))
        # A lone max_limit_w is a sweep choice (the daily-vs-max pick), not
        # a hardware declaration; only an explicit min+max pair counts here.
        if low is None or high is None:
            return None
        return _range_from_mapping(dict(min_w=low, max_w=high))
    if isinstance(source, dict):
        if "supported_limits_w" in source:
            return parse_supported_limits(source["supported_limits_w"])
        return _range_from_mapping(source)
    if isinstance(source, (list, tuple)):
        values = [_finite_number(v, "supported limit") for v in source]
        if not values or any(v <= 0 for v in values):
            raise ValueError("supported limits must be positive")
        return ("allowed", frozenset(values))
    raise ValueError("unsupported supported-limits declaration: %r" % (source,))


def _supported_allows(supported, limit_w):
    if supported is None:
        return False
    if supported[0] == "range":
        _, low, high = supported
        return (low is None or limit_w >= low) and (high is None or limit_w <= high)
    return float(limit_w) in supported[1]


def validate_limit(limit_w, supported=None):
    """Return ``limit_w`` as a float if valid and hardware-supported."""
    value = _finite_number(limit_w, "power limit")
    if value <= 0:
        raise ValueError("power limit must be positive: %r" % (limit_w,))
    parsed = parse_supported_limits(supported) if not (
        isinstance(supported, tuple) and supported
        and supported[0] in ("range", "allowed")) else supported
    if parsed is None:
        raise ValueError("no hardware-supported limits declared for %s W" % value)
    if not _supported_allows(parsed, value):
        raise ValueError("power limit %s W is not hardware-supported (%s)"
                         % (value, _describe_supported(parsed)))
    return value


def _describe_supported(supported):
    if supported is None:
        return "none declared"
    if supported[0] == "range":
        return "supported range %s..%s W" % (supported[1], supported[2])
    return "supported limits %s W" % sorted(supported[1])


def validate_limits(limits, supported=None):
    """Validate a candidate list against hardware-supported limits.

    Returns the sorted list of unique limits as floats. Raises ValueError
    for an empty or oversized list, duplicates, non-positive or non-finite
    values, or any limit the hardware declaration does not support. When
    ``supported`` is ``None`` only structural checks run (used for plans
    that must not execute anything); execution paths pass a declaration.
    """
    if not isinstance(limits, (list, tuple)) or not limits:
        raise ValueError("supply a nonempty limits_w list")
    if len(limits) > MAX_LIMITS:
        raise ValueError("at most %d power limits per sweep" % MAX_LIMITS)
    values = []
    for item in limits:
        value = _finite_number(item, "power limit")
        if value <= 0:
            raise ValueError("power limit must be positive: %r" % (item,))
        values.append(value)
    if len(set(values)) != len(values):
        raise ValueError("power limits must be unique")
    if supported is not None:
        parsed = supported if (isinstance(supported, tuple) and supported
                                and supported[0] in ("range", "allowed")) \
            else parse_supported_limits(supported)
        for value in values:
            if not _supported_allows(parsed, value):
                raise ValueError("power limit %s W is not hardware-supported (%s)"
                                 % (value, _describe_supported(parsed)))
    return sorted(values)


def _row_number(row, *keys):
    for key in keys:
        if key in row and row[key] is not None:
            value = row[key]
            if isinstance(value, bool):
                return None
            try:
                number = float(value)
            except (TypeError, ValueError):
                return None
            return number if math.isfinite(number) else None
    return None


def _annotated_row(row):
    out = dict(row)
    watts = _row_number(out, "W_avg", "avg_W", "power_w_avg", "power_w")
    thr = _row_number(out, "throughput_tok_s", "tok_s", "tokens_per_s", "throughput")
    if watts is not None:
        out["W_avg"] = watts
    if thr is not None:
        out["throughput_tok_s"] = thr
    if watts and thr is not None and watts > 0:
        out["perf_per_watt"] = thr / watts
    return out


def pareto_frontier(rows):
    """Pareto on throughput, efficiency and TTFT. Without TTFT compare watts and throughput.

    Rows without a finite positive throughput or finite W_avg are skipped.
    Exact (W_avg, throughput) duplicates keep only the first row. The
    frontier is returned sorted by W_avg ascending, each row annotated
    with normalised ``W_avg``/``throughput_tok_s``/``perf_per_watt``.
    """
    points = []
    seen = set()
    for raw in rows or []:
        if not isinstance(raw, dict):
            continue
        row = _annotated_row(raw)
        watts = row.get("W_avg")
        thr = row.get("throughput_tok_s")
        if watts is None or watts<=0 or thr is None or thr <= 0:
            continue
        key = (watts, thr, _row_number(row,"TTFT_ms","ttft_ms"))
        if key in seen:
            continue
        seen.add(key)
        points.append(row)
    frontier = []
    for row in points:
        def dominates(other):
            a=_row_number(other,"TTFT_ms","ttft_ms")
            b=_row_number(row,"TTFT_ms","ttft_ms")
            if a is None and b is None:
                x,y=-other["W_avg"],-row["W_avg"]
                a=b=0
            elif a is None or b is None or min(other["W_avg"],row["W_avg"])<=0:
                return False
            else:
                x,y=other["perf_per_watt"],row["perf_per_watt"]
            return (x>=y and other["throughput_tok_s"]>=row["throughput_tok_s"] and a<=b
                    and (x>y or a<b or other["throughput_tok_s"]>row["throughput_tok_s"]))
        dominated = any(dominates(o) for o in points if o is not row)
        if not dominated:
            frontier.append(row)
    frontier.sort(key=lambda r: (r["W_avg"], r["throughput_tok_s"]))
    return frontier


def _pick_summary(row):
    if row is None:
        return None
    return dict(
        limit_w=_row_number(row, "limit_w", "limit", "cap_w"),
        W_avg=_row_number(row, "W_avg", "avg_W", "power_w_avg", "power_w"),
        throughput_tok_s=_row_number(row, "throughput_tok_s", "tok_s",
                                     "tokens_per_s", "throughput"),
        perf_per_watt=_row_number(row, "perf_per_watt"),
        peak_temp_C=_row_number(row, "peak_temp_C", "temp_c", "temperature_c"),
    )


def compare_daily_vs_max(rows, daily_limit_w=None, max_limit_w=None):
    """Compare a daily-driving cap against running at the maximum cap.

    The daily pick is the highest-throughput row whose applied limit (or,
    failing that, measured ``W_avg``) is at or under ``daily_limit_w``; with
    no daily cap given it is the most efficient (best perf/W) frontier row.
    The max pick is the row applied at ``max_limit_w`` when present, else
    the highest-throughput row. Percentages compare the two picks and are
    ``None`` when either pick or a needed value is missing.
    """
    points = []
    for raw in rows or []:
        if isinstance(raw, dict):
            row = _annotated_row(raw)
            if row.get("throughput_tok_s") is not None and row["throughput_tok_s"] > 0:
                points.append(row)
    daily_row = None
    if daily_limit_w is not None:
        cap = _finite_number(daily_limit_w, "daily_limit_w")
        if cap <= 0:
            raise ValueError("daily_limit_w must be positive")
        eligible = []
        for row in points:
            applied = _row_number(row, "limit_w", "limit", "cap_w")
            watts = row.get("W_avg")
            basis = applied if applied is not None else watts
            if basis is not None and basis <= cap:
                eligible.append(row)
        if eligible:
            daily_row = max(eligible, key=lambda r: (
                r["throughput_tok_s"], r.get("perf_per_watt") or 0.0,
                -(r.get("W_avg") or math.inf)))
    else:
        frontier = pareto_frontier(points)
        if frontier:
            daily_row = max(frontier, key=lambda r: (
                r.get("perf_per_watt") or 0.0, r["throughput_tok_s"]))
    max_row = None
    if max_limit_w is not None and points:
        cap = _finite_number(max_limit_w, "max_limit_w")
        if cap <= 0:
            raise ValueError("max_limit_w must be positive")
        exact = [r for r in points
                 if _row_number(r, "limit_w", "limit", "cap_w") == cap]
        max_row = (max(exact, key=lambda r: r["throughput_tok_s"])
                   if exact else max(points, key=lambda r: r["throughput_tok_s"]))
    elif points:
        max_row = max(points, key=lambda r: r["throughput_tok_s"])
    daily = _pick_summary(daily_row)
    maximum = _pick_summary(max_row)

    def pct(numerator, denominator):
        if numerator is None or denominator in (None, 0):
            return None
        return 100.0 * numerator / denominator

    result = dict(daily_limit_w=daily_limit_w, max_limit_w=max_limit_w,
                  daily=daily, max=maximum,
                  throughput_retained_pct=None, throughput_loss_pct=None,
                  power_saved_pct=None, perf_per_watt_gain_pct=None)
    if daily and maximum and daily["throughput_tok_s"] and maximum["throughput_tok_s"]:
        retained = pct(daily["throughput_tok_s"], maximum["throughput_tok_s"])
        result["throughput_retained_pct"] = retained
        result["throughput_loss_pct"] = (100.0 - retained) if retained is not None else None
    if daily and maximum and daily["W_avg"] is not None and maximum["W_avg"]:
        saved = pct(maximum["W_avg"] - daily["W_avg"], maximum["W_avg"])
        result["power_saved_pct"] = saved
    if daily and maximum and daily["perf_per_watt"] and maximum["perf_per_watt"]:
        result["perf_per_watt_gain_pct"] = pct(
            daily["perf_per_watt"] - maximum["perf_per_watt"],
            maximum["perf_per_watt"])
    return result


daily_vs_max = compare_daily_vs_max


def _plot_points(rows):
    points = []
    for raw in rows or []:
        if not isinstance(raw, dict):
            continue
        row = _annotated_row(raw)
        watts = row.get("W_avg")
        if watts is None:
            watts = _row_number(row, "limit_w", "limit", "cap_w")
        thr = row.get("throughput_tok_s")
        if watts is None or thr is None:
            continue
        points.append((row, watts, thr))
    return points


def render_svg_plot(rows, frontier=None, title="Power sweep: throughput vs average watts"):
    """Render a deterministic SVG scatter with the Pareto frontier polyline."""
    width, height = 800, 520
    left, right, top, bottom = 90, 770, 50, 450
    points = _plot_points(rows)
    if not points:
        raise ValueError("no rows with watts and throughput to plot")
    if frontier is None:
        frontier_rows = pareto_frontier(rows)
    else:
        frontier_rows = [_annotated_row(r) for r in frontier if isinstance(r, dict)]
    frontier_keys = set()
    for row in frontier_rows:
        watts = row.get("W_avg")
        if watts is None:
            watts = _row_number(row, "limit_w", "limit", "cap_w")
        thr = row.get("throughput_tok_s")
        if watts is not None and thr is not None:
            frontier_keys.add((watts, thr))
    xs = [w for _, w, _ in points]
    ys = [t for _, _, t in points]
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(ys), max(ys)
    if x_hi == x_lo:
        x_hi = x_lo + 1.0
    if y_hi == y_lo:
        y_hi = y_lo + 1.0
    x_pad = 0.05 * (x_hi - x_lo)
    y_pad = 0.08 * (y_hi - y_lo)
    x_lo -= x_pad
    x_hi += x_pad
    y_lo = max(0.0, y_lo - y_pad)
    y_hi += y_pad

    def px(value):
        return left + (value - x_lo) / (x_hi - x_lo) * (right - left)

    def py(value):
        return bottom - (value - y_lo) / (y_hi - y_lo) * (bottom - top)

    esc = xml.sax.saxutils.escape
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
        'viewBox="0 0 %d %d" role="img">' % (width, height, width, height),
        "<title>%s</title>" % esc(title),
        '<rect x="0" y="0" width="%d" height="%d" fill="#ffffff"/>' % (width, height),
        '<text x="%d" y="28" font-family="sans-serif" font-size="16" '
        'text-anchor="middle">%s</text>' % (width // 2, esc(title)),
        '<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#333333"/>' % (left, top, left, bottom),
        '<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#333333"/>' % (left, bottom, right, bottom),
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = left + frac * (right - left)
        gy = top + frac * (bottom - top)
        out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#e5e5e5"/>' % (gx, top, gx, bottom))
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e5e5e5"/>' % (left, gy, right, gy))
    ordered = sorted(points, key=lambda p: (p[1], p[2]))
    frontier_pts = [(w, t) for _, w, t in ordered if (w, t) in frontier_keys]
    if len(frontier_pts) >= 2:
        coords = " ".join("%.1f,%.1f" % (px(w), py(t)) for w, t in frontier_pts)
        out.append('<polyline points="%s" fill="none" stroke="#b00020" stroke-width="2"/>' % coords)
    for row, watts, thr in ordered:
        on_frontier = (watts, thr) in frontier_keys
        fill = "#b00020" if on_frontier else "#2456a6"
        label = _row_number(row, "limit_w", "limit", "cap_w")
        caption = ("%s W cap" % ("%g" % label)) if label is not None else ""
        latency=_row_number(row,"TTFT_ms","ttft_ms")
        if latency is not None and watts>0:
            caption+=f" · {thr/watts:.3f} tok/s/W · {latency:.1f} ms"
        out.append('<circle cx="%.1f" cy="%.1f" r="5" fill="%s"><title>%s</title></circle>'
                   % (px(watts), py(thr), fill,
                      esc("%s, %.2f W, %.2f tok/s" % (caption, watts, thr))))
        if caption:
            out.append('<text x="%.1f" y="%.1f" font-family="sans-serif" font-size="11">%s</text>'
                       % (px(watts) + 8, py(thr) - 8, esc(caption)))
    out.append('<text x="%.1f" y="%d" font-family="sans-serif" font-size="13" '
               'text-anchor="middle">Average watts (W_avg)</text>'
               % ((left + right) / 2, height - 15))
    out.append('<text x="18" y="%.1f" font-family="sans-serif" font-size="13" '
               'text-anchor="middle" transform="rotate(-90 18 %.1f)">Throughput (tokens/s)</text>'
               % ((top + bottom) / 2, (top + bottom) / 2))
    out.append('<text x="%d" y="%d" font-family="sans-serif" font-size="11" '
               'text-anchor="end">%.2f</text>' % (right, bottom + 20, x_hi))
    out.append('<text x="%d" y="%d" font-family="sans-serif" font-size="11" '
               'text-anchor="start">%.2f</text>' % (left, bottom + 20, x_lo))
    out.append('<text x="%d" y="%d" font-family="sans-serif" font-size="11" '
               'text-anchor="end">%.2f</text>' % (left - 6, top + 4, y_hi))
    out.append('<text x="%d" y="%d" font-family="sans-serif" font-size="11" '
               'text-anchor="end">%.2f</text>' % (left - 6, bottom, y_lo))
    out.append("</svg>")
    return "\n".join(out) + "\n"


render_svg = render_svg_plot


def write_svg_plot(path, rows, frontier=None, title="Power sweep: throughput vs average watts"):
    """Write ``render_svg_plot`` output to ``path`` and return the Path."""
    target = Path(path)
    target.write_text(render_svg_plot(rows, frontier=frontier, title=title),
                      encoding="utf-8")
    return target


def _command_argv(command, label):
    if command is None:
        return None
    if isinstance(command, (str, Path)):
        return [str(command)]
    if isinstance(command, (list, tuple)) and command and all(
            isinstance(part, (str, int, float)) and not isinstance(part, bool)
            for part in command):
        return [str(part) for part in command]
    raise ValueError("%s must be an argv list or a single path" % label)


def _substitute_limit(argv, value, original=None):
    out = []
    used = False
    for part in argv:
        if "{original_limit_w}" in part or "{original_w}" in part:
            if original is None:
                raise ValueError("no original limit captured for %r" % (argv,))
            part = part.replace("{original_limit_w}", "%g" % original)
            part = part.replace("{original_w}", "%g" % original)
            used = True
        if "{limit_w}" in part:
            if value is None:
                raise ValueError("no limit value for %r" % (argv,))
            part = part.replace("{limit_w}", "%g" % value)
            used = True
        out.append(part)
    return out, used


def _parse_limit_text(text):
    body = str(text).strip()
    if not body:
        return None
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    if isinstance(data, dict):
        for key in ("limit_w", "power_limit_w", "power_limit", "watts", "W"):
            if key in data:
                return _finite_number(data[key], key)
        return None
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        return float(data)
    match = re.search(r"[0-9]+(?:\.[0-9]+)?", body)
    return float(match.group(0)) if match else None


class PowerLimitGuard:
    """Apply power limits through trusted commands and always restore.

    ``get_limit`` reads the original limit on entry; ``set_limit`` applies
    a candidate; ``restore_limit`` (or ``set_limit`` with the original)
    restores it. ``{limit_w}``/``{original_limit_w}`` placeholders in argv
    are substituted; with no placeholder the value is sent as JSON on
    stdin (``{"limit_w": value}``). Restore is idempotent, runs on exit,
    on exception, and from the SIGINT/SIGTERM handler installed while the
    guard is active in the main thread.
    """

    def __init__(self, set_limit=None, get_limit=None, restore_limit=None,
                 supported=None, runner=None, timeout_s=30.0):
        self.set_limit = _command_argv(set_limit, "set_limit")
        self.get_limit = _command_argv(get_limit, "get_limit")
        self.restore_limit = _command_argv(restore_limit, "restore_limit")
        self.supported = None if supported is None else (
            supported if (isinstance(supported, tuple) and supported
                          and supported[0] in ("range", "allowed"))
            else parse_supported_limits(supported))
        self.runner = runner or _default_runner
        self.timeout_s = float(timeout_s)
        self.original_limit_w = None
        self.current_limit_w = None
        self.changed = False
        self.restored = False
        self.restore_error = None
        self._old_handlers = {}

    def _run_command(self, argv, value=None, original=None, expect_stdout=False):
        substituted, used = _substitute_limit(argv, value, original)
        payload = None
        if not used and value is not None:
            payload = json.dumps(dict(limit_w=value))
        if self.runner is _default_runner:
            proc = subprocess.run(substituted, input=payload, capture_output=True,
                                  text=True, timeout=self.timeout_s, check=False)
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError("%s exited %d: %s"
                                   % (substituted[0], proc.returncode, detail[:300]))
            return proc.stdout
        result = self.runner(substituted, self.timeout_s, payload) \
            if _accepts_payload(self.runner) else self.runner(substituted, self.timeout_s)
        return _runner_text(result) if expect_stdout else result

    def capture_original(self):
        if self.get_limit is None:
            return None
        text = self._run_command(self.get_limit, expect_stdout=True)
        value = _parse_limit_text(text)
        if value is None or value <= 0:
            raise ValueError("get_limit did not return a positive limit: %r"
                             % (str(text)[:120],))
        self.original_limit_w = value
        return value

    def apply(self, limit_w):
        value = validate_limit(limit_w, self.supported) \
            if self.supported is not None else _finite_number(limit_w, "power limit")
        if value <= 0:
            raise ValueError("power limit must be positive")
        if self.set_limit is None:
            self.current_limit_w = value
            return value
        self._run_command(self.set_limit, value=value, original=self.original_limit_w)
        self.current_limit_w = value
        self.changed = True
        self.restored = False
        return value

    def restore(self):
        """Restore the original limit once. Returns True if a restore ran."""
        if self.restored or not self.changed:
            return False
        try:
            if self.restore_limit is not None:
                has_original = any("{original" in p or "{limit_w}" in p
                                   for p in self.restore_limit)
                self._run_command(
                    self.restore_limit,
                    value=self.original_limit_w if has_original else None,
                    original=self.original_limit_w)
            elif self.set_limit is not None and self.original_limit_w is not None:
                self._run_command(self.set_limit, value=self.original_limit_w,
                                  original=self.original_limit_w)
            elif self.set_limit is not None:
                raise ValueError("no original limit captured; cannot restore")
            # No limit commands at all: the adapter owned the limit itself.
        except Exception as exc:
            self.restore_error = "%s: %s" % (type(exc).__name__, exc)
            raise
        finally:
            self.restored = True
            self.current_limit_w = self.original_limit_w
        return True

    def handle_signal(self, signum, frame=None):
        """Restore, then raise KeyboardInterrupt (SIGINT) or SystemExit."""
        try:
            self.restore()
        except Exception:
            pass
        if signum == signal.SIGINT:
            raise KeyboardInterrupt("interrupted; original power limit restore attempted")
        raise SystemExit(128 + int(signum))

    def _install_handlers(self):
        if threading.current_thread() is not threading.main_thread():
            return
        for name in ("SIGINT", "SIGTERM"):
            signum = getattr(signal, name, None)
            if signum is None:
                continue
            try:
                self._old_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, self.handle_signal)
            except (ValueError, OSError):
                pass

    def _uninstall_handlers(self):
        if threading.current_thread() is not threading.main_thread():
            return
        for signum, handler in list(self._old_handlers.items()):
            try:
                signal.signal(signum, handler)
            except (ValueError, OSError):
                pass
        self._old_handlers.clear()

    def __enter__(self):
        self.capture_original()
        self._install_handlers()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.restore()
        except Exception:
            if exc_type is None:
                self._uninstall_handlers()
                raise
        self._uninstall_handlers()
        return False


def _accepts_payload(runner):
    try:
        import inspect
        return len(inspect.signature(runner).parameters) >= 3
    except (TypeError, ValueError):
        return False


def power_limit(set_limit=None, get_limit=None, restore_limit=None,
                supported=None, runner=None, timeout_s=30.0):
    """Context manager form of PowerLimitGuard (apply via ``guard.apply``)."""
    return PowerLimitGuard(set_limit=set_limit, get_limit=get_limit,
                           restore_limit=restore_limit, supported=supported,
                           runner=runner, timeout_s=timeout_s)


def _adapter_argv(config, strict=False):
    adapter = config.get("adapter")
    if adapter is None:
        return None
    if isinstance(adapter, (list, tuple)):
        return _command_argv(list(adapter), "adapter")
    path = Path(str(adapter)).expanduser()
    if not strict:
        return [str(path)]
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise ValueError("adapter not found: %s" % (adapter,)) from exc
    return [str(resolved)]


def _probe_supported(argument, timeout_s):
    argv = _command_argv(argument, "probe_limits")
    proc = subprocess.run(argv, capture_output=True, text=True,
                          timeout=timeout_s, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError("probe_limits %s exited %d: %s"
                           % (argv[0], proc.returncode, detail[:300]))
    try:
        data = json.loads(proc.stdout)
    except ValueError as exc:
        raise ValueError("probe_limits did not return JSON") from exc
    if isinstance(data, dict) and "supported_limits_w" in data:
        data = data["supported_limits_w"]
    parsed = parse_supported_limits(data)
    if parsed is None:
        raise ValueError("probe_limits returned no supported limits")
    return parsed


def _describe_parsed(parsed):
    if parsed is None:
        return None
    if parsed[0] == "range":
        return dict(kind="range", min_w=parsed[1], max_w=parsed[2])
    return dict(kind="allowed", limits_w=sorted(parsed[1]))


def _fixture_rows(config, limits):
    raw = config.get("results")
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) > MAX_RESULTS:
        raise ValueError("results must be a list of at most %d rows" % MAX_RESULTS)
    allowed = set(limits)
    rows = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("each results row must be an object")
        row = _annotated_row(item)
        limit = _row_number(row, "limit_w", "limit", "cap_w")
        if limit is None or limit not in allowed:
            raise ValueError("fixture result limit %r is not in limits_w" % (limit,))
        thr = row.get("throughput_tok_s")
        if thr is None or thr <= 0:
            raise ValueError("fixture result for %s W needs throughput_tok_s > 0" % limit)
        row["limit_w"] = limit
        rows.append(row)
    return rows


def _adapter_measure(adapter_argv, payload, timeout_s):
    proc = subprocess.run(adapter_argv, input=json.dumps(payload), capture_output=True,
                          text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError("adapter exited %d: %s" % (proc.returncode, detail[:400]))
    try:
        data = json.loads(proc.stdout)
    except ValueError as exc:
        raise ValueError("adapter did not return JSON on stdout") from exc
    if not isinstance(data, dict):
        raise ValueError("adapter must return a JSON object")
    row = _annotated_row(data)
    thr = row.get("throughput_tok_s")
    if thr is None or thr <= 0:
        raise ValueError("adapter result needs throughput_tok_s > 0")
    return row


def run_sweep(config, execute=False, machine=None, daily_limit_w=None,
              max_limit_w=None, interval_s=DEFAULT_INTERVAL_S,
              sampler=None, runner=None):
    """Plan or execute a power-limit sweep from a trusted config dict.

    Without ``execute`` nothing external runs: limits are structurally
    validated (and checked against a statically declared supported range
    when present), rows come from any trusted fixture ``results``, and the
    result is marked ``executed: False``. With ``execute`` every limit must
    be validated against hardware-supported limits declared statically or
    by ``probe_limits`` before the adapter, probe, or any limit command
    runs; the original limit is restored on errors and signals.
    """
    if not isinstance(config, dict):
        raise ValueError("sweep config must be a JSON object")
    kind = normalize_machine(machine if machine is not None
                             else config.get("machine", "fixture"))
    daily = daily_limit_w if daily_limit_w is not None else config.get("daily_limit_w")
    maximum = max_limit_w if max_limit_w is not None else config.get("max_limit_w")
    if daily is not None:
        daily = _finite_number(daily, "daily_limit_w")
        if daily <= 0:
            raise ValueError("daily_limit_w must be positive")
    if maximum is not None:
        maximum = _finite_number(maximum, "max_limit_w")
        if maximum <= 0:
            raise ValueError("max_limit_w must be positive")
    if daily is not None and maximum is not None and daily > maximum:
        raise ValueError("daily_limit_w must not exceed max_limit_w")
    timeout_s = config.get("timeout_s", 120)
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) \
            or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be a positive finite number")
    timeout_s = float(timeout_s)

    supported = parse_supported_limits(config)
    probe_used = False
    if execute and supported is None and config.get("probe_limits") is not None:
        supported = _probe_supported(config["probe_limits"], timeout_s)
        probe_used = True
    if execute and supported is None:
        raise ValueError("refusing --execute: no hardware-supported limits "
                         "declared (supported_limits_w or probe_limits)")
    limits = validate_limits(config.get("limits_w"), supported)
    if supported is not None:
        for label, value in (("daily_limit_w", daily), ("max_limit_w", maximum)):
            if value is not None and not _supported_allows(supported, value):
                raise ValueError("%s %s W is not hardware-supported (%s)"
                                 % (label, value, _describe_supported(supported)))

    adapter_argv = _adapter_argv(config, strict=execute) \
        if execute or config.get("adapter") else None
    fixture_rows = _fixture_rows(config, limits)
    rows = []
    guard = None
    restored = None
    restore_error = None
    if execute:
        if adapter_argv is None:
            raise ValueError("executing a sweep needs an adapter")
        guard = PowerLimitGuard(
            set_limit=config.get("set_limit"), get_limit=config.get("get_limit"),
            restore_limit=config.get("restore_limit"), supported=supported,
            timeout_s=min(timeout_s, 30.0))
        with guard:
            for limit in limits:
                guard.apply(limit)
                payload = dict(limit_w=limit, machine=kind,
                               workload=config.get("workload") or {})
                with sample_power(kind, sampler=sampler, runner=runner,
                                  interval_s=interval_s) as tele:
                    measured = _adapter_measure(adapter_argv, payload, timeout_s)
                row = dict(measured)
                row["limit_w"] = limit
                if tele.get("W_avg") is not None:
                    row["W_avg"] = tele["W_avg"]
                    row["W_max"] = tele.get("W_max")
                    row["peak_temp_C"] = tele.get("peak_temp_C")
                    row["samples"] = tele.get("samples")
                    row["telemetry_source"] = tele.get("source")
                row = _annotated_row(row)
                rows.append(row)
        restored = guard.restored
        restore_error = guard.restore_error
    elif fixture_rows is not None:
        rows = fixture_rows
    else:
        rows = [dict(limit_w=limit, status="planned") for limit in limits]

    frontier = pareto_frontier(rows)
    adapter_name = None
    if adapter_argv:
        adapter_name = Path(adapter_argv[0]).name
    return dict(
        schema=SCHEMA, executed=bool(execute), machine=kind,
        limits_w=limits,
        supported_limits=_describe_parsed(supported),
        supported_limits_unverified=bool(supported is None),
        probe_used=probe_used, adapter_name=adapter_name,
        rows=rows,
        pareto_frontier=frontier,
        pareto_limits_w=[r.get("limit_w") for r in frontier],
        daily_vs_max=compare_daily_vs_max(rows, daily, maximum),
        restored=restored, restore_error=restore_error,
    )


sweep = run_sweep


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("sweep", help="plan or execute a power-limit sweep")
    p.add_argument("config", type=Path, help="trusted local sweep config JSON")
    p.add_argument("--execute", action="store_true",
                   help="run the trusted adapter at validated hardware-supported "
                        "limits (restores the original limit afterwards)")
    p.add_argument("--output", type=Path, default=None,
                   help="write the receipt JSON to this new file")
    p.add_argument("--plot", type=Path, default=None,
                   help="write the Pareto SVG plot to this file")
    p.add_argument("--machine", default=None,
                   help="mac, windows, wsl, linux or fixture (overrides config)")
    p.add_argument("--daily-w", type=float, default=None, dest="daily_w")
    p.add_argument("--max-w", type=float, default=None, dest="max_w")
    p.add_argument("--interval-s", type=float, default=DEFAULT_INTERVAL_S,
                   dest="interval_s")
    args = parser.parse_args(argv)
    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        result = run_sweep(config, execute=args.execute, machine=args.machine,
                           daily_limit_w=args.daily_w, max_limit_w=args.max_w,
                           interval_s=args.interval_s)
        if args.plot is not None:
            write_svg_plot(args.plot, result["rows"],
                           frontier=result["pareto_frontier"])
            result = dict(result, plot_name=args.plot.name)
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as handle:
                json.dump(result, handle, indent=2, allow_nan=False)
                handle.write("\n")
            result = dict(result, receipt_name=args.output.name)
    except KeyboardInterrupt:
        print("error: interrupted (original power limit restore attempted)",
              file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
