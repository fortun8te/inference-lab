#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Executable adapter for the standalone RMSNorm kernel harnesses.

Protocol: read one JSON object from stdin:

    {"variant": "reference" | "candidate", "op": "rmsnorm",
     "phase": "gate" | "bench"}

Unknown extra keys are ignored. Any missing or mistyped required field,
any other variant/op/phase value, or invalid JSON exits nonzero (2 for a
malformed request, 1 for build/run/gate/validation failure) with nothing
on stdout; diagnostics go to stderr.

On success stdout is exactly one JSON object:

    gate:  {"stages": [true, true, true, true, true]}
           (only when every stage passed; otherwise nonzero exit)
    bench: {"durations_ns": [30 positive integers], "bytes_moved": int}

The adapter builds and runs the platform harness binary from local source
in this directory only (rmsnorm_metal.mm on macOS, rmsnorm_cuda.cu
elsewhere). It never downloads anything and never substitutes CPU timings
for device timings: without a working GPU build it fails nonzero.
Binaries are cached in .build/ beside this script and rebuilt when the
source is newer. To trial a candidate kernel, edit the candidate kernel
in your local scratch copy of kernels/ and run this adapter from there.
"""

import hashlib
import os
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD_DIR = HERE / ".build"
BUILD_TIMEOUT_S = 600
RUN_TIMEOUT_S = 600


def fail(message, code):
    print(f"adapter: {message}", file=sys.stderr)
    return code


def binary_name():
    if sys.platform == "darwin":
        return "rmsnorm_metal"
    if sys.platform.startswith("win"):
        return "rmsnorm_cuda.exe"
    return "rmsnorm_cuda"


def source_name():
    return "rmsnorm_metal.mm" if sys.platform == "darwin" else "rmsnorm_cuda.cu"


def find_binary():
    name = binary_name()
    for candidate in (BUILD_DIR / name, HERE / name):
        if candidate.is_file():
            return candidate
    return None


def is_newer(path, other):
    try:
        return path.stat().st_mtime > other.stat().st_mtime
    except OSError:
        return False


def build_binary():
    """Compile the harness from local source. Returns Path or None."""
    source = HERE / source_name()
    if not source.is_file():
        print(f"adapter: missing harness source {source}", file=sys.stderr)
        return None
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    out = binary_path()
    temp = out.with_name(str(os.getpid()) + "-" + out.name)
    if sys.platform == "darwin":
        compiler = shutil.which("clang++")
        if compiler is None:
            print("adapter: clang++ not found on PATH", file=sys.stderr)
            return None
        cmd = [compiler, "-O2", "-std=c++17", "-framework", "Foundation",
               "-framework", "Metal", "-o", str(temp), str(source)]
    else:
        nvcc = shutil.which("nvcc")
        if nvcc is None:
            print("adapter: nvcc not found on PATH (CUDA build impossible)",
                  file=sys.stderr)
            return None
        cmd = [nvcc, "-O3", "-arch=sm_120", "-std=c++17", "-o", str(temp), str(source)]
    print(f"adapter: building {out.name} from {source.name}", file=sys.stderr)
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True,
                              timeout=BUILD_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"adapter: build failed to run: {exc}", file=sys.stderr)
        return None
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr)
    if proc.returncode != 0 or not temp.is_file():
        print(f"adapter: build failed (exit {proc.returncode})",
              file=sys.stderr)
        return None
    os.replace(temp,out)
    return out


def binary_path():
    material = (HERE / source_name()).read_bytes() + Path(__file__).read_bytes() + sys.platform.encode()
    return BUILD_DIR / (hashlib.sha256(material).hexdigest()[:20]+"-"+binary_name())


def ensure_binary():
    path=binary_path()
    return path if path.is_file() and not path.is_symlink() else build_binary()


def run_harness(binary, variant, phase):
    """Run the harness once. Returns (returncode, parsed_json_or_None)."""
    try:
        proc = subprocess.run(
            [str(binary), "--variant", variant, "--phase", phase],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            timeout=RUN_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"adapter: harness failed to run: {exc}", file=sys.stderr)
        return 1, None
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr)
    if proc.returncode != 0:
        print(f"adapter: harness exited {proc.returncode}", file=sys.stderr)
        return proc.returncode, None
    try:
        # The harness prints exactly one JSON object on stdout.
        parsed = json.loads(proc.stdout)
    except ValueError:
        print("adapter: harness stdout is not a single JSON object",
              file=sys.stderr)
        return 1, None
    if not isinstance(parsed, dict):
        print("adapter: harness stdout JSON is not an object", file=sys.stderr)
        return 1, None
    return 0, parsed


def validate_gate(parsed):
    stages = parsed.get("stages")
    if not isinstance(stages, list) or len(stages) != 5:
        return False
    # JSON true parses to Python True; require exactly that, per stage.
    return all(stage is True for stage in stages)


def validate_bench(parsed):
    """Return (durations_as_ints, bytes_moved) or None when invalid."""
    durations = parsed.get("durations_ns")
    moved = parsed.get("bytes_moved")
    if not isinstance(durations, list) or len(durations) != 30:
        return None
    if isinstance(moved, bool) or not isinstance(moved, int) or moved <= 0:
        return None
    out = []
    for value in durations:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(value) or value <= 0:
            return None
        ns = int(round(value))
        if ns < 1:
            return None
        out.append(ns)
    return out, moved


def main():
    raw = sys.stdin.read()
    try:
        request = json.loads(raw)
    except ValueError:
        return fail("stdin is not valid JSON", 2)
    if not isinstance(request, dict):
        return fail("stdin JSON must be an object", 2)
    variant = request.get("variant")
    op = request.get("op")
    phase = request.get("phase")
    if variant not in ("reference", "candidate"):
        return fail(f"unsupported variant: {variant!r}", 2)
    if op != "rmsnorm":
        return fail(f"unsupported op: {op!r}", 2)
    if phase not in ("gate", "bench"):
        return fail(f"unsupported phase: {phase!r}", 2)

    binary = ensure_binary()
    if binary is None:
        return fail("no harness binary available and build failed", 1)
    code, parsed = run_harness(binary, variant, phase)
    if code != 0 or parsed is None:
        return 1

    if phase == "gate":
        if not validate_gate(parsed):
            return fail("gate did not pass all five stages", 1)
        print(json.dumps({"stages": [True, True, True, True, True]}))
        return 0

    checked = validate_bench(parsed)
    if checked is None:
        return fail("bench output failed validation", 1)
    durations, moved = checked
    print(json.dumps({"durations_ns": durations, "bytes_moved": moved}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
