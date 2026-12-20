# RMSNorm kernel harness (CUDA + Metal)

Standalone one-op RMSNorm harnesses for the inference-lab refinement loop.
Each platform is a single compilation unit with two device kernels
(`reference` and `candidate`), an independent CPU oracle, a five-stage
correctness gate, and a device-timestamped bench. `adapter.py` is the
executable front door: it builds the harness from local source and speaks
the JSON protocol below. Nothing here downloads code, installs drivers,
or substitutes CPU timings for device timings.

## Files

| File | Role |
| --- | --- |
| `rmsnorm_cuda.cu` | CUDA harness: reference + candidate kernels, CPU oracle, gate stages, CUDA-event bench, CLI. |
| `rmsnorm_metal.mm` | Metal harness: embedded shader (both kernels), host code, CPU oracle, gate stages, counter-sample bench, CLI. |
| `adapter.py` | Executable stdin/stdout JSON adapter. Builds (`.build/`) and runs the platform binary. |
| `Makefile` | Build and compile-check targets. |
| `LICENSE` | MIT license for this directory (repo root license applies too). |

## Math and interface

RMSNorm over the last dimension, fp32 in and out, `eps = 1e-6`:

```
y[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]     (per row)
```

Harness binaries take `--variant reference|candidate --phase gate|bench`
and print exactly one JSON object on stdout (diagnostics on stderr):

- `gate` → `{"stages": [bool, bool, bool, bool, bool]}`, exit nonzero if
  any stage is false.
- `bench` → `{"durations_ns": [30 positive integers], "bytes_moved": int}`.

The CPU oracle is independent of both kernels: sequential loops,
double-precision accumulation, literal formula. Gate comparisons use
`|got - want| <= 1e-3 + 1e-3 * |want|` and require finite outputs.
Inputs come from a fixed splitmix64 generator (same spec on both
platforms), so runs are reproducible.

## Adapter protocol

```sh
echo '{"variant":"reference","op":"rmsnorm","phase":"gate"}' | ./adapter.py
# {"stages": [true, true, true, true, true]}

echo '{"variant":"candidate","op":"rmsnorm","phase":"bench"}' | ./adapter.py
# {"durations_ns": [/* 30 positive integers */], "bytes_moved": 33570816}
```

Rules:

- Required fields: `variant`, `op`, `phase`. Extra keys are ignored.
- Malformed JSON, missing/mistyped fields, or unknown values exit 2.
  Build failure, harness failure, gate failure, or invalid harness
  output exits 1. Failures print nothing on stdout.
- `gate` succeeds (exit 0) only when all five stages are `true`.
- `bench` succeeds only with exactly 30 finite positive durations and a
  positive integer `bytes_moved`.
- Platform: macOS uses the Metal harness; Linux/Windows use CUDA
  (`rmsnorm_cuda.exe` on Windows). The matching compiler must be on
  `PATH` (`clang++` with the Metal/Foundation frameworks, or `nvcc`).
  A missing compiler or GPU fails nonzero; there is no CPU fallback.
- Binaries are cached in `.build/` and rebuilt when the harness source
  is newer. Build and run timeouts are 600 s each.

Treat `adapter.py` as a trusted local executable in the same sense as
the refine.py runner: review it before running on a worker machine.

## Candidate rule

The candidate is local source inside your dedicated scratch checkout of
this `kernels/` directory. To trial a variant, edit only the candidate
kernel (`RmsNormCandidate` in `rmsnorm_cuda.cu`, `rmsnorm_cand` in the
embedded shader in `rmsnorm_metal.mm`), rerun the adapter from that
checkout, and it rebuilds automatically. The shipped candidate is a
float4-vectorized kernel (scalar path when `hidden % 4 != 0`) against
the scalar shared-memory reference. Keep the kernel signature, buffer
indices, and one-block-per-row dispatch unless you update both hosts,
the stage shapes, and this README together.

## Gate stages

All five stages run on every gate invocation and report independently:

1. **Smoke** — 4×64 random input vs oracle.
2. **Shapes** — 8 shapes vs oracle: 1×512, 4×1024, 16×2048,
   128×4096, 1024×8192, 64×768, 128×1536, 2048×256.
3. **Adversarial** — 8×1024 crafted rows vs oracle: all-zeros, ±1e4
   alternating, 1e-7 tiny, single 1e3 spike, constant 3.14, large-scale
   random (×100), tiny-scale random (×1e-6), ±1 pairs; weights include
   zeros, a large 10.0, and a negative −3.0. Outputs must be finite.
4. **Determinism** — 64×2048 run three times; outputs must be bitwise
   identical (`memcmp`).
5. **Tails** — hidden sizes 1, 2, 3, 5, 17, 100, 127, 1023 (9 rows
   each) vs oracle; every element including the final partial group
   must match.

## Bench

Fixed shape 8192 rows × 4096 hidden, fp32. Five untimed warmup launches,
then 30 timed launches. Each duration brackets a single launch:

- CUDA: `cudaEventRecord` pair around the launch (device timestamps).
- Metal: `MTLCounterSampleBuffer` timestamp samples at indices 0 and 1
  around the dispatch (device timestamps in nanoseconds). If counter
  sampling is unavailable on the device, bench fails nonzero.

`bytes_moved` counts logical fp32 traffic for one launch:
read x (8192·4096·4) + read w once (4096·4) + write y (8192·4096·4)
= 268,451,840 bytes. Cache reuse is not subtracted, so treat the implied
bandwidth (`bytes_moved / duration`) as a logical-traffic figure, not a
DRAM measurement. One oracle spot-check on the bench inputs runs before
timing, so a wrong kernel cannot produce a fast-but-invalid bench here.

## Build and compile checks

```sh
make metal    # .build/rmsnorm_metal                    (macOS)
make cuda     # .build/rmsnorm_cuda                     (needs nvcc)
make check    # compile-only checks, no GPU execution
```

`make check` verifies: Metal host compiles (`clang++ -c`), the embedded
shader compiles standalone (`xcrun metal` on the extracted raw string),
and `adapter.py` parses (`py_compile`). The CUDA target compiles with
`nvcc -O3 -std=c++17` and defaults to nvcc's own architecture selection;
override with `make cuda NVCC_FLAGS=...` for a specific `sm_XX`.

## Limitations

- Compile-checked, not GPU-run, in the authoring environment for this
  directory: see the delivery report for exactly which checks ran.
  First real gate/bench runs must happen on the target GPU.
- CUDA requires an NVIDIA GPU + matching driver/toolkit (`nvcc` on
  PATH). Metal requires macOS with a Metal-capable device. No GPU or
  no compiler means a clean nonzero failure, never fake timings.
- Metal timestamp counters are device-dependent; unsupported devices
  fail bench (gate is unaffected).
- One block/threadgroup per row: very large `hidden` values are handled
  by strided loops, but extreme shapes beyond the gate set are untested.
- `eps` is fixed at 1e-6 and dtype is fp32 only; change `kEps` in both
  hosts (and the shader buffer value) together if you need otherwise.
- Timings are single-launch device durations with no graph capture,
  occupancy tuning, or multi-stream overlap. Compare variants only on
  the same machine, driver, and bench shape.

## License

MIT. See `LICENSE` in this directory and the repository root `LICENSE`.
