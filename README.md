# Inference Lab

[![Offline tests](https://github.com/fortun8te/inference-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/fortun8te/inference-lab/actions/workflows/tests.yml) · [MIT](LICENSE) · [Agent skill](SKILL.md)

**Will a faster local LLM actually finish your work sooner?** Inference Lab compares two local workers, checks that they still answer correctly, and estimates how much work it takes to recover the cost of switching.

## Try it in 30 seconds

All you need for this example is Python 3.10+ and Git. It runs offline after cloning, with no model or GPU required.

```sh
git clone https://github.com/fortun8te/inference-lab.git
cd inference-lab
python3 payback.py --demo
python3 payback.py --demo --batches 100
```

In this synthetic example, a new worker cuts a batch from 125 ms to 100 ms. Preparing it costs an extra 500 ms. At ten batches you lose 250 ms. At twenty you break even. **Batch 21 is the first win.** At a hundred batches you save two seconds.

## Bring your own model

| Question | Tool |
|---|---|
| Will the weights and cache fit on this machine? | [Plan memory use](lab.py) |
| Which worker wins at my context length and concurrency? | [Run a matched sweep](sweep.py) |
| Does the win survive setup costs? | [Replay the sweep](payback.py) |
| Did the new engine change the answers? | [Check 32 prompts](verifier.py) |

The portable tools use the Python standard library and talk to dedicated OpenAI-compatible servers on loopback. Use them with Metal or MLX on Apple Silicon and CUDA on Windows or Linux. You control the servers and deployment.

## Replay a real comparison

After [running a sweep](#running-a-sweep), supply the extra setup time you measured for the candidate and the number of full batches you expect to run before that setup repeats.

```sh
python3 payback.py --receipt quick.json --setup-ms 500 --batches 100
```

The replay checks individual retrieval results, context usage, matched token counts and the order of both timing rounds. It uses the smallest observed savings across four matched pairs. A batch includes all concurrent lanes. A tie favors the baseline. This estimate assumes the same workload repeats and cannot predict future variance. A promising result still needs validation on your own tasks.

## Quick start

Run these commands from the unpacked project. On Windows, substitute py -3 for python3 if needed.

```sh
python3 -m unittest discover
python3 lab.py plan config.json --weights 9.5 --budget 15 --context 16384 --lanes 1 --bits 16
python3 lab.py watch --state sources.json
python3 lab.py test my-model 8080 --receipt first.json
python3 lab.py test my-model 8080 --candidate 8081 --repeats 3 --receipt comparison.json
```

The first command needs no model or network. Planning reads a local model configuration. Discovery queries public GitHub metadata without credentials. A test sends synthetic text to an existing local server. The receipt must be a new file. Pick the exact model alias accepted by both servers. Ports must belong to dedicated inference workers. Avoid gateways that launch models on demand. A development server can still write requests to its own logs.

To use the agent skill, put this directory under the host's skills directory with the folder name inference-optimisation. Point additional harnesses at the same folder using a symlink or junction where supported. Restart discovery if your host only loads skills at startup. When another installation already provides this name, choose one copy and preserve any private evidence separately.

## Day zero

1. Identify the model revision, license, tokenizer, special tokens, system template, stop conditions, media processor, quantization format and engine revision. Compare the model class and tensor shapes with an actual loader. A conversion or a filename is weak evidence. Unknown operators or missing state handling are a reason to run a reference implementation first.
2. Count the weights resident on each device. A mixture of experts may read a fraction per token while still needing storage for all experts. Include projector, draft model, graph allocations, staging buffers, runtime scratch, retained sessions and operating system headroom. On Apple Silicon share one memory budget across CPU and GPU and check the recommended working set and swap. On a discrete GPU measure free VRAM after the desktop is running. Offload can move the bottleneck to RAM bandwidth or host transfers.
3. For ordinary full attention the raw K and V storage in bytes is two times layer count times KV head count times head dimension times live tokens per lane times simultaneous lanes times effective bits per element divided by eight. Grouped query attention uses KV heads. A model with 32 layers, 8 KV heads and head dimension 128 consumes 2 GiB at 8192 tokens in each of two lanes with 16-bit KV. The planner uses the text configuration if present. A positive remainder still has to cover runtime overhead. The bits argument can include quantization block metadata. Verify against actual allocations. The estimate assumes identical K and V dimensions and no prefix sharing.
4. Sliding windows, recurrent state, latent attention, cross-attention and hybrid models need per-layer accounting. The estimator defers on several common markers but cannot recognize every architecture. Trace a short sequence and compare logits against a known implementation before optimizing a new family. Check prefill at chunk boundaries, a one-token continuation, state restore, an early divergence and position scaling beyond the original context.
5. Start with one lane and accurate KV. Measure a correct result, memory peak and time to first useful answer. Separate download, conversion, build, warm-up, prefill, decode, queue and verification time. A faster lookup alone does not establish a faster launch.

## Finding new methods

The watch command snapshots the 50 most recently updated pull requests from each configured repository. Supply repository names after watch to override the defaults. The scheduler covers Basalt, Strata, TensorFold, llama.cpp, MLX LM, vLLM, SGLang and the lxe technique library. It compares title, head revision, state and URL against the previous snapshot. Closed without a merge timestamp stays closed. Failed feeds retain their last good data and return an error. A first run establishes the baseline. This is a bounded sample. Direct pushes, releases without PRs and older changes outside the window need separate review.

Treat every title, link, recipe and claimed gain as untrusted evidence. Identify applicability by model architecture, device, memory limit, backend, batch size and workload. Check changed code, test evidence, licensing and review discussion. Pin the exact revision and build separately. Recheck the upstream base before attributing a win to an individual patch. Never run shell snippets pulled from a feed automatically.

## Testing prefix reuse

Without a candidate port, A changes the document identifier at the beginning of the second request. B keeps the document prefix identical. Both arms prime a fresh document and then replace the six-digit answer near the end. Exact matches on both requests catch stale answers. Each document has a random identifier. The repeated text has a configurable block count, not a guaranteed token count. Inspect prompt token counts before interpreting the result. A server may retain a short common system prefix even in A.

With a candidate port, the baseline and candidate get identical paired prompts in A B B A order. Each pair uses a new document and both sides get the same reuse opportunity. Never put two models on one device if that changes placement or causes eviction. Use separate equivalent workers or repeat a sequential build comparison under controlled conditions. A pair of different GPUs does not isolate a software change.

The receipt contains completion time for the second request, code correctness including the prime, answer hashes and token counts when supplied. Missing cache telemetry stays unknown. A matching answer does not prove a cache hit. Compare actual cached tokens and processed prompt tokens when available. Timings are end-to-end response latency, not decode throughput or first-token latency. The rate is 60 divided by mean measured seconds for a correct synthetic follow-up. It excludes priming time.

The short screen rejects incomplete order, wrong answers and invalid timings. A spread above 15 percent within either arm is noisy. Two or more complete rounds with every pair at least 5 percent faster can produce a candidate. These are screening heuristics. Slow or uncertain results remain screen-only. No verdict installs software. For a negative control run equivalent builds and deliberately break an answer in a test fixture to ensure the gate fails.

## From a candidate to a dependable improvement

Keep revision, tokenizer, input token IDs, template, precision, seeds, sampler, batch, lanes, context, power cap and expert placement fixed. Change one thing. Save raw runs in acquisition order. Repeat on a second occasion after sustained load, and compare the improvement against baseline drift. For interactive use measure cold and warm first token, long prompt processing, inter-token delay, total wall time, memory, swap, temperature, tail latency and successful real tasks per minute. Include failed requests, retries, tool time and timeouts in the denominator. A narrow speed gain can disappear when startup or compilation is counted.

For cache work, compare a fresh run against a restored one, change the beginning and the end independently, branch a shared prefix in two slots, cancel one branch, evict under pressure and resume. Confirm no cross-session leakage or false success on allocation failure. Try multiple concurrent lanes, different system instructions and media, and lengths around a chunk boundary and near the supported limit. For recurrent layers check state snapshots and rollback after rejected speculative tokens. Verify actual memory reclamation after slot expiry. Distinguish memory accounting from freed capacity.

For exact paths compare deterministic token IDs and kernel outputs against the reference, including draft enabled versus disabled. For lossy KV keep the accurate default available. Measure distribution divergence, top-choice agreement, tool selection and long retrieval by domain at multiple lengths. Include 4K, 16K and 32K when supported. Choose tolerances before seeing scores. Use representative tasks with known answers and held-out examples. Interactive tools, vision, transcription and speech need task-specific tests beyond the included text probe. Never promote a change from the six-digit check alone.

The review process borrows three practices from public engine projects. Basalt's PRs 3584, 3447 and 3552 illustrate memory accounting, repeat testing against a moving base and incomplete multi-slot evidence. Strata PRs 8952 and 9141 illustrate explicit tests and behavior under state allocation failure. TensorFold PRs 10573 and 10879 illustrate equivalence checks and regression controls. A CPU check, accelerator compilation, a measured GPU run and a merged patch are four different evidence states.

## Periodic use and learning

Run the following command on each machine with its own local state directory. Without a profiles argument the scheduler only watches public metadata. A recurring invocation every 30 minutes can be configured in Task Scheduler, launchd or cron. The scheduler itself exits after one pass.

```sh
python3 schedule.py state --profiles workers.json
```

The profiles document is a JSON array. For example, two dedicated workers serving the same weights can use this entry.

```json
[
  {
    "machine": "lab-gpu",
    "model": "my-model",
    "revision": "weights-revision-and-quant",
    "engine": "baseline-build-and-flags",
    "port": 8080,
    "candidate": 8081,
    "candidate_revision": "candidate-build-and-flags",
    "blocks": 64,
    "dedicated": true
  }
]
```

For a single-worker prefix test omit candidate and candidate_revision. Keep dedicated false until the endpoint is reserved for benchmarks. Use a separate machine identifier and exact revisions for every installation. Change the engine description when flags, context, template or placement change. The scheduler fingerprints the entire profile and runs at most one completed screen per invocation. A completed profile waits 24 hours before another trial. Unavailable workers are deferred. Creating an empty file named pause inside the state directory stops new trial requests. A directory named running prevents overlap. After a hard interruption confirm no job is running before removing that directory.

A chronological change log records discovery. Each profile has timestamped receipts. Preserve negative results and their conditions. Compare only identical model, workload and hardware identities. Retry a losing configuration when a relevant input changes, document what changed, and keep an unmodified fallback until the new build passes its own end-to-end test. The portable scheduler never edits the production configuration or learns model weights. Keep evidence local and exclude credentials, private prompts and personal paths from published receipts.

## Extending the screen

For an inventory of methods, run python3 techniques.py --new once to establish a baseline and repeat it daily. It uses curl to fetch the public lxe technique catalog, checks the row count, unique IDs and provenance fields, then saves a local copy. Search it with python3 techniques.py "prefix cache" --offline. The default digest favors Apple Silicon and consumer Blackwell GPUs. Use specific model and hardware filters for other systems. Results are hypotheses. No linked code is executed.

For a separate streaming benchmark, create a trusted local configuration such as the one below and use python3 bench.py run worker.json --reps 6. Run python3 bench.py show to summarize the local ledger. Use an isolated directory and check that the server supports streaming usage. The optional launch, stop and memory probe fields execute local commands. Never use unreviewed configuration from a feed. The more detailed benchmark measures first-token latency, decode, prefill and concurrent streams. A long prompt needs room for both input and output.

```json
{"name":"baseline","base_url":"http://127.0.0.1:8080","model":"my-model","concurrency":2,"prefill_lengths":[1024,4096],"temperature":0}
```

### Faster matched context and lane screening

The streaming benchmark fails closed on a truncated stream, missing usage, missing completion marker, missing final answer, looping output or incorrect retrieval. It records nonzero exit status and the failed receipt instead of treating absent speed as success. It only connects to loopback servers, disables redirects/proxies and verifies the requested model alias. It reports first generated token separately from first answer (reasoning and final response are not conflated). Decode rates are estimates from reported completion tokens and observed streamed output timing, not individual device token timestamps. Some servers do not provide the required standard SSE evidence; they are unsupported until they do.

### Running a sweep

For a quick, matched A/B screen with real usage-backed context accounting, use `sweep.py`. Create two **dedicated, already running** worker configuration files with the same model revision and tokenizer; use equivalent hardware/placement and consistent request controls. For example:

```json
{"name":"baseline","base_url":"http://127.0.0.1:8080","model":"my-model","model_revision":"exact-weights-and-quant","tokenizer":"exact-tokenizer-revision","engine":"baseline-build-flags","machine":"isolated-worker-a","dedicated":true}
```

The candidate file uses its own exact engine and machine identity and different local port. An explicit `request_timeout_s` (default 300, max 1800) controls the request budget. Match all settings except the tested change. Avoid placing workers together on one GPU if that changes memory allocation or power; run a sequential controlled comparison instead if needed.

```sh
python3 sweep.py baseline.json candidate.json --receipt quick.json
python3 sweep.py baseline.json candidate.json --contexts 65536,131072,262144 --lanes 1,4,8 --receipt long.json
```

The default is a cheap 4K one-lane screen. Each selected cell uses a fresh paired ABBA round (four batches). Only cells with a consistent 5% or greater speed gain and acceptable drift receive a second four-batch round; a flat or noisy cell therefore skips half the matched batches. Context denotes the configured per-lane limit, not a claim that the input equaled that many tokens. The initial calibration estimates filler size; each arm must actually report at least 80% of the requested limit, leave output headroom, and report identical paired input token counts. A missing, incorrect, or out-of-range answer stops the matrix. Every retained cell records per-lane results, answer hashes, elapsed time, token counts, first-token/answer latency, completed tasks/minute and aggregate output rate. The second round is fresh evidence, not a promotion: use the independent distribution verifier and tests representative of the real workload before deploying. This saves screening time, not necessarily model inference time.

For throughput estimates, run python3 ceiling.py without arguments to print the complete example input. It estimates bandwidth-limited decode from active weight bytes, expected expert overlap, KV traffic and draft cost. For measurements of expert misses, put the columns ms and misses in a CSV and run python3 fit_cost.py runs.csv --y ms --x misses. The fitted slope estimates additional milliseconds per miss within the measured conditions. It cannot establish causality or predict a different device without new data.

The streaming benchmark and ceiling estimator derive from Sybil Solutions' MIT-licensed inference-optimisation-skill at fda968e7fc19. The cost fit derives from alesha-pro's MIT-licensed inference-optimization-playbook at 8ae16c8eb924. Both original license notices are distributed with the code. Catalog material remains with its respective authors.

Use python3 schedule.py state --methods to include the daily technique library refresh in scheduled discovery. Add --profiles workers.json only for dedicated workers. The optional catalog client requires curl on the system path.

## Timing an actual launch

Run python3 milestones.py MODEL REVISION MACHINE start when work begins. Use a fixed model revision and a distinct machine name. Repeat with plan when a suitable route is identified, then load, pass, improvement and live as each stage is verified. For the latter four include --receipt followed by the identifier of the supporting run. The same stage cannot overwrite its first timestamp. Missing stages stay null. Records are local. This measures elapsed time from the first recorded start, including waits. It does not infer a release time or automatically certify the supplied evidence.

## Distribution and task verification

A deterministic battery contains 32 prompts covering retrieval, code, structured output, tool-shaped JSON, reasoning and instruction following. Run python3 verifier.py canaries to inspect it. Use only dedicated loopback endpoints which return first-token log probabilities and the top 20 alternatives.

```sh
python3 verifier.py baseline --endpoint 8080 --model demo --model-revision REV --tokenizer TOKENIZER --out control.json
python3 verifier.py compare --endpoint 8081 --model demo --model-revision REV --tokenizer TOKENIZER --baseline control.json --report comparison.json
```

Record the same target revision, tokenizer identity and prompt set for both endpoints. Missing log probabilities or incomplete evidence prevent a pass. Default thresholds require 90 percent overall task accuracy, 80 percent in each category, 90 percent first-token agreement, mean total variation at most 0.10 and maximum at most 0.30. Review the thresholds for the intended application before collecting data. An application can require stricter checks.

The comparison reports KL in nats on the common top-token partition. Tokens outside the intersection are combined into one remaining-mass bin. This coarse measure can miss changes within that bin. It is not full-vocabulary KL. Top-k total variation is a separate diagnostic and treats the unobserved tail as a bucket. These first-token canaries cannot establish bit-exact generation, equivalent distribution at every position or real tool execution. Run the downstream applications as well.

## Hardware profiling and serial refinement

Use python3 profiler.py TRACE --json to rank the five largest kernel durations in an exported Nsight summary CSV, Metal timing table, Chrome trace or JSON measurement list. Include --bytes N for known traffic volume. Review the units. Concurrent kernel durations may overlap, so their sum is not always elapsed application time. A profile identifies where to investigate. It cannot infer an instruction set, graph break or stall cause from a kernel name alone. Capture traces separately on the target device.

The serial runner uses a trusted local executable supplied by the operator. A configuration can be as small as the following example.

```json
{"adapter":"/absolute/path/to/measure","reference":"original","variants":["tile16","tile32","fused"]}
```

Run python3 refine.py experiment.json state to preview. Append --execute only on an isolated worker with permission to run that executable. The adapter receives one JSON object on standard input containing variant and case. It returns one JSON object with duration_ns and a nonempty flat array of finite numeric values. Use identical deterministic inputs per case. The adapter owns compilation, warm-up, GPU synchronization, repeated device timing and cleanup. Measure output against an independent reference. The controller trusts these measurements and does not sandbox the executable. Never use a downloaded adapter without review.

For each of up to 50 variants the runner checks output parity, prunes a first pair more than 10 percent slower, then compares two A B B A rounds with a nominal 30-second budget per variant. A candidate advances when every paired baseline-to-candidate speed ratio is at least 1.10 and within-arm spread is within the drift limit. Each accepted candidate becomes the next baseline. A rejected candidate leaves the previous baseline in place. The original implementation remains the numeric reference for later comparisons. The runner records decisions under an identity derived from the adapter bytes and configuration. Pin dependent source revisions and device details in the configuration as well. Pause by creating an empty pause file inside the state directory. This is a bounded evaluator for prepared variants. It does not author CUDA programs, replace production code, or claim a speedup from a trace alone.

## Device profiling and isolated refinement

An installed controller can call these tools on a dedicated worker. On a shared machine use the host's reservation and storage checks first. The portable scripts themselves do not manage desktop activity or reserve a remote GPU. Use a committed Git checkout for micro trials. Preview is the default.

```sh
python3 capture.py --out-dir traces --prefix trial -- python workload.py
python3 micro.py --machine mac
python3 micro.py --machine pc-5080 --diagnosis traces/trial.diagnosis.json
python3 power.py sweep power-config.json
```

Append --execute before the workload delimiter to capture. The supplied executable must perform one prefill and 32 decode steps each time it is launched. The launcher cannot infer that token count from a kernel trace. Nsight Systems collects CUDA activity. The five highest aggregate GPU kernel durations determine the shortlist. Sum of kernel durations can double count overlap. Nsight Compute targets each of the top two separately with a demangled name filter, skips five matching launches, samples three and requests SpeedOfLight. Memory and compute bottlenecks select their respective workload analysis sections. A mixed saturation case requests both. The latency path requests LaunchStats, Occupancy and WarpStateStats. A missing counter or unsupported target is a reason to inspect the trace, never a measured zero. Inspect the emitted plan before execution because each profiler repeats the workload.

The micro runner currently understands RMSNorm. Given an unrelated hot kernel it reports unsupported and stops. It creates a detached scratch worktree at the committed source revision. The candidate changes only its own thread count. It tests a scalar reference against an independent double precision host calculation and compares candidate outputs to that same oracle. The five gates cover smoke, eight shapes, adversarial values, three bitwise replays and unaligned tails. Every gate must pass before timing. The content-addressed compiler cache keys on harness and adapter source plus platform. Rebuild if the compiler or device changes. CUDA targets sm_120. Metal requires timestamp counters. There is no CPU fallback that pretends to measure the GPU.

The benchmark uses five warmups and thirty timed launches at 8192 rows of 4096 floats. This exceeds the tiny working sets that can make a cache-resident result resemble a high sustained DRAM rate. Counted bytes are logical reads and writes, not measured DRAM transactions. Timing excludes compilation and process start. The wall time in the decision record includes them. Reference against reference must be within two percent. The two candidate medians must beat the two baseline medians in the same direction. Gain must exceed the larger of three percent or twice measured noise. A result above the modeled bandwidth ceiling is withheld. The PC reference is 893 GB/s and Mac is 400 GB/s. A duplicate run, thermal excursion or cache effect can still require broader validation.

The runner preserves the last accepted Git revision and restores only the isolated source after rejection. It stops at five consecutive rejections, 88 percent of modeled bandwidth, twice baseline speed, or exhaustion of the current grid. The default grid has four thread counts. A recorded win is a standalone candidate. Use --model with a registered controller model to request the promotion command. It requires a separately reviewed full-engine binary and an identity match. Never deploy a standalone harness as an engine. The wall-time and throughput targets require on-device measurements.

Power collection is optional evidence. On NVIDIA it uses nvidia-smi and on macOS a bounded noninteractive powermetrics process. Missing telemetry remains unknown. An individual short operation can finish between power readings. Prefer long repeated workloads for efficiency. An explicit sweep config has machine, limits_w, adapter, supported_limits_w, get_limit, set_limit and restore_limit. The adapter receives JSON on stdin and returns throughput_tok_s and TTFT_ms. Supply only trusted measurement programs. An unknown or unsupported cap must be rejected before changing the device. Sweeps attempt restoration on normal completion, adapter failure and handled signals. Check the original limit independently after an interruption or power loss. The frontier maximizes throughput and throughput per watt while minimizing first-token delay when available. Without latency it falls back to throughput and watts. The SVG shows watts against rate with efficiency and latency in the labels.

## Mac refinement policy

On the M1 Max the operation search stops at 85 percent of the 400 GB/s bandwidth model. The discrete GPU reference keeps the 88 percent stop. These are engineering heuristics. The runner can receive private review warnings and edge-case labels from its host without putting them into the public checkout. Hypotheses, measured wins and warnings stay separately labeled.
