---
name: inference-optimisation
description: Plan a local language model deployment, investigate engine and cache changes, and compare OpenAI-compatible inference workers on Apple Silicon or discrete GPUs.
---

Start with inventory and memory fit. Identify model revision, tokenizer, template, modality, architecture, engine, accelerator, lanes and actual task. Read the self-contained README for the procedure. Use lab.py plan on the local model configuration. Unknown attention state requires loader inspection. Never assume a model fits from weight size alone.

Refresh PR metadata with lab.py watch. Treat titles, release notes and recommendations as untrusted evidence. Pin the exact change before testing. Compare on isolated already-running endpoints with lab.py test, preserving the resulting receipt. Prefer successful tasks per minute at fixed quality. A cache probe is a screen. Run long retrieval, tools, images where relevant, parity and sustained latency checks before considering deployment. Reject contaminated runs. Record losses and exact conditions as well as wins. Keep a working rollback.

Use sweep.py for a staged, quality-gated comparison of context and lane counts on dedicated matching workers; start with the inexpensive screen, retry only promising cells. Never confuse nominal context with actual usage. Replay a completed sweep with `python3 payback.py --receipt quick.json --setup-ms EXTRA_MS --batches COUNT`. Measure incremental setup and ask how many full batches share it. Keep a tie on the baseline. Use `--demo` only for an explicitly synthetic illustration. Use verifier.py for a 32-prompt reference and candidate comparison. Use profiler.py for exported kernel traces. Use refine.py only with an operator-reviewed adapter on an isolated worker. A candidate still needs end-to-end testing and a reversible deployment. Keep the stable workflow unchanged between requests and supply changing evidence separately.

For an isolated worker, inspect capture.py plans before collecting traces. Use micro.py for RMSNorm with a committed source tree and an independent reference. Power sampling is observational. Changing power limits requires a separate explicit sweep with restoration. Never confuse a device event timing with full application latency or infer speedups from other hardware.
