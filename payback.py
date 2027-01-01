"""Estimate when a faster local worker repays its extra setup time."""
import argparse
import json
import math
from decimal import Decimal
from pathlib import Path

from lab import judge


def replay(cell, setup_ms, batches):
    """Treat the receipt as local evidence, never trusting its headline alone."""
    arms, lanes, context = cell["arms"], cell["lanes"], cell["context_limit"]
    if (type(lanes) is not int or not 1 <= lanes <= 16 or type(context) is not int
            or not 2048 <= context <= 262144 or len(arms) not in (4, 8)):
        raise ValueError("invalid sweep dimensions")
    for i, arm in enumerate(arms):
        if (arm["arm"] != "ABBA"[i % 4] or arm["round"] != i // 4 + 1
                or arm["pair"] != (i % 4) // 2 or arm["correct"] is not True
                or len(arm["rows"]) != lanes or type(arm["seconds"]) not in (int, float)
                or not math.isfinite(arm["seconds"]) or arm["seconds"] <= 0):
            raise ValueError("invalid order, timing or incomplete batch")
        counts = []
        for row in arm["rows"]:
            n = row["prompt_tokens"]
            if (row["correct"] is not True or row["context_ok"] is not True
                    or type(n) is not int or not .8 * context <= n <= context - 96):
                raise ValueError("retrieval or context check failed")
            counts.append(n)
        if i % 2 and counts != previous:
            raise ValueError("paired prompt lengths differ")
        previous = counts
    report = {"context": context, "lanes": lanes, "decision": "keep baseline"}
    result = judge(arms, tasks_per_batch=lanes)
    if result["verdict"] != "candidate" or cell["verdict"] != "candidate":
        return dict(report, reason=result["verdict"] if result["verdict"] != "candidate"
                    else "original sweep did not qualify")
    times = [Decimal(str(a["seconds"])) for a in arms]
    savings = min((times[i] - times[i + 1]) * (1 if i % 4 == 0 else -1)
                  for i in range(0, 8, 2)) * 1000
    setup = Decimal(str(setup_ms))
    # Require positive net time saved. An exact tie still favors the baseline.
    first = int(setup // savings) + 1
    if batches >= first:
        report["decision"] = "validate on real tasks"
    return dict(report, first_profitable_batch=first, min_saved_ms_per_batch=float(savings),
                net_ms_at_requested_volume=float(savings * batches - setup))


def evaluate(receipt, setup_ms, batches):
    if (type(setup_ms) not in (float, int) or not math.isfinite(setup_ms) or setup_ms < 0
            or type(batches) is not int or batches < 1):
        raise ValueError("supply nonnegative setup time and a positive batch count")
    if (receipt["schema"] != "inference-lab/sweep-v1" or receipt["status"] != "screen-completed"
            or not 1 <= len(receipt["cells"]) <= 24):
        raise ValueError("expected a completed sweep-v1 receipt")
    a, b = receipt["workers"]
    for key in ("model_revision", "tokenizer"):
        if not isinstance(a[key], str) or not a[key].strip() or a[key] != b[key]:
            raise ValueError("workers must use matching weights and tokenizer")
    return [replay(cell, setup_ms, batches) for cell in receipt["cells"]]


def demo():
    workers = [dict(model_revision="example", tokenizer="example") for _ in range(2)]
    arms = [dict(arm=k, round=i // 4 + 1, pair=i % 4 // 2, correct=True,
                 seconds=.125 if k == "A" else .100,
                 rows=[dict(correct=True, context_ok=True, prompt_tokens=3600)])
            for i, k in enumerate("ABBAABBA")]
    return dict(schema="inference-lab/sweep-v1", status="screen-completed", workers=workers,
                cells=[dict(context_limit=4096, lanes=1, verdict="candidate", arms=arms)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="use synthetic timings completely offline")
    source.add_argument("--receipt", type=Path)
    parser.add_argument("--setup-ms", type=float, help="extra setup time for the candidate")
    parser.add_argument("--batches", type=int, help="expected full batches per setup")
    args = parser.parse_args()
    if not args.demo and (args.setup_ms is None or args.batches is None):
        parser.error("real receipts require --setup-ms and --batches")
    try:
        data = demo() if args.demo else json.loads(args.receipt.read_text(encoding="utf-8"))
        setup = 500 if args.setup_ms is None else args.setup_ms
        batches = 10 if args.batches is None else args.batches
        print(json.dumps(dict(synthetic=args.demo, setup_ms=setup, batches=batches,
                              results=evaluate(data, setup, batches)), indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
