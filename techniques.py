#!/usr/bin/env python3
"""Search a private, refreshable snapshot of lxe's public inference catalog."""
import argparse
import concurrent.futures
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

API = "https://inference-optimization.lxe.co/api/techniques"
CACHE = Path.home() / ".cache/inference-lab/techniques-v1.json"
LIBRARY = CACHE.parent
PINNED = LIBRARY / "lxe-e6a8d73bf162"
MODELS = {"glimmer": "Muse-Glimmer-1.5-30B", "nano": "Mistral-5-Nano-95B-A7B",
          "qwen4": "Qwen4-35B-A3B"}
MAX_SIZE = 32 * 1024 * 1024
SEEN = CACHE.parent / "seen-ids.json"
NEW_REPORT = CACHE.parent / "TECHNIQUES.md"
# Our hardware and models: entries matching these are listed first in the --new digest
OURS_GPU = re.compile(r"rtx ?50[789]0|5080|sm_?120|geforce|16 ?gb|wddm|windows|wsl", re.I)
OURS_MAC = re.compile(r"apple m1|m1 max|m1 pro|apple silicon|metal|mlx", re.I)
NEWER_MAC = re.compile(r"\bm[2-5]\b|m[2-5] (pro|max|ultra)|apple1\d|\bnax\b", re.I)
OURS_MODEL = re.compile(r"glimmer|muse|nano|nemochonk|mistral.?5|qwen.?4|inkling|nanbeige|cohere|parakeet", re.I)


def page(offset):
    # No user query, paths, or system inventory go to the server.
    url = f"{API}?sort=name&limit=100&offset={offset}"
    raw = subprocess.check_output(
        ["curl", "-q", "--fail", "--silent", "--show-error", "--max-time", "20",
         "--max-filesize", "5000000", "--retry", "1", "--proto", "=https", url],
        timeout=45)
    return json.loads(raw)


def validate(rows, total):
    if not isinstance(rows, list) or not 1 <= total <= 5000 or len(rows) != total:
        raise ValueError("Incomplete catalog")
    for row in rows:
        if not isinstance(row, dict) or not re.fullmatch(r"[a-z0-9-]+", row["id"]):
            raise ValueError("Malformed technique ID")
        for key in ("name", "summary", "category"):
            if not isinstance(row[key], str):
                raise ValueError("Missing technique metadata")
        for key in ("hardware_tags", "model_tags", "projects"):
            if not isinstance(row[key], list):
                raise ValueError("Missing filters")
        if not isinstance(row["lineage"], dict):
            raise ValueError("Missing provenance")
    if len({r["id"] for r in rows}) != total:
        raise ValueError("Duplicate techniques during refresh")
    return rows


def download():
    first = page(0)
    total = first["total"]
    if not 1 <= total <= 5000:
        raise ValueError("Unexpected catalog size")
    rows = first["items"]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for batch in pool.map(page, range(100, total, 100)):
            if batch["total"] != total:
                raise ValueError("Catalog changed during refresh")
            rows.extend(batch["items"])
    validate(rows, total)
    raw = json.dumps(dict(rows=rows, total=total, fetched=time.time()), ensure_ascii=False).encode()
    if len(raw) > MAX_SIZE:
        raise ValueError("Snapshot too large")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=CACHE.parent, delete=False) as f:
        f.write(raw)
    os.replace(f.name, CACHE)
    return json.loads(raw)


def catalog(offline=False, refresh=False):
    old = None
    for path in (CACHE, PINNED / "catalog.json"):
        try:
            stat = path.stat()
            # Do not hydrate an offloaded iCloud archive during an offline lookup.
            if stat.st_size > MAX_SIZE or (getattr(stat, "st_flags", 0) & 0x40000000):
                continue
            d = json.loads(path.read_bytes())
            validate(d["rows"], d["total"])
            if isinstance(d["fetched"], (int, float)):
                old = d
                break
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if offline:
        if old is None:
            raise ValueError("No valid offline snapshot. Run once with --refresh.")
        return old
    if not refresh and old and time.time() - old["fetched"] < 86400:
        return old
    try:
        return download()
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as err:
        if not old:
            raise
        print(f"Refresh failed ({type(err).__name__}). Using previous snapshot.", file=sys.stderr)
        return old


def search(rows, query, model, hardware):
    terms = query.lower().split()
    model = MODELS.get(model.lower(), model).lower()
    ranked = []
    for r in rows:
        if model and model not in [str(tag).lower() for tag in r["model_tags"]]:
            continue
        if hardware and hardware.lower() not in [str(tag).lower() for tag in r["hardware_tags"]]:
            continue
        title = r["name"].lower()
        summary = r["summary"].lower()
        body = json.dumps({k: r.get(k) for k in ("category", "bottleneck", "projects",
                          "hardware", "models", "hardware_features", "model_features")}).lower()
        if all(t in title or t in summary or t in body for t in terms):
            score = sum(4 * (t in title) + 2 * (t in summary) for t in terms)
            ranked.append((score, r))
    return [r for _, r in sorted(ranked, key=lambda x: (-x[0], x[1]["id"]))]


def compact(r):
    projects = [dict(project=p.get("project"), status=p.get("status"), date=p.get("date"),
                     result=str(p.get("result") or "")[:360]) for p in r["projects"] if isinstance(p, dict)]
    urls = [u for u in (r["lineage"].get("source_urls") or [])
            if isinstance(u, str) and u.startswith("https://")]
    file = PINNED / "techniques" / str(r["category"]) / (r["id"] + ".md")
    pinned = str(file) if re.fullmatch(r"[a-z0-9-]+", r["category"]) and file.is_file() else None
    return dict(id=r["id"], name=r["name"], summary=r["summary"][:400],
                original_2026_12_19=pinned,
                hardware=r["hardware_tags"], models=r["model_tags"], observations=projects[:3],
                sources=urls[:4], record=API + "/" + r["id"])


def new_digest(quiet=False):
    """List catalog entries added or re-dated since the last call; ours first. The first call only seeds the list."""
    d = catalog()
    now = {r["id"]: str(r.get("date") or "") for r in d["rows"]}
    try:
        seen = json.loads(SEEN.read_text())
    except (OSError, ValueError):
        seen = None
    SEEN.parent.mkdir(parents=True, exist_ok=True)
    if seen is None:
        SEEN.write_text(json.dumps(now))
        print(f"Seeded {len(now)} known techniques; the next refresh lists what is new.")
        return 0
    fresh = [r for r in d["rows"] if r["id"] not in seen or (now[r["id"]] and now[r["id"]] != seen.get(r["id"]))]
    def ours(r):
        hw = " ".join(map(str, r["hardware_tags"]))
        mac = bool(OURS_MAC.search(hw)) and not NEWER_MAC.search(hw + " " + r["name"])
        return bool(OURS_GPU.search(hw)) or mac, bool(OURS_MODEL.search(" ".join(map(str, r["model_tags"])) + " " + r["name"]))
    fresh.sort(key=lambda r: (not ours(r)[0], not ours(r)[1], r["category"], r["id"]))
    lines = [f"# New inference techniques · {datetime.date.today().isoformat()}", "",
             f"{len(fresh)} new or updated of {d['total']} (lxe library). Ours first: our GPU or Mac, or our models. "
             "Untrusted third-party observations: check the source and reproduce before using.", ""]
    for r in fresh[:25]:
        hw, mo = ours(r)
        tag = " + ".join(x for x, ok in (("our hardware", hw), ("our model", mo)) if ok) or "other"
        lines.append(f"- [{tag}] **{r['name']}** ({r['category']}) {r['summary'][:220]} · {API}/{r['id']}")
    if fresh:
        NEW_REPORT.parent.mkdir(parents=True, exist_ok=True)
        NEW_REPORT.write_text("\n".join(lines) + "\n")
    SEEN.write_text(json.dumps(now))
    if not quiet or fresh:
        print(f"{len(fresh)} new or updated technique(s)" + (f"; digest {NEW_REPORT}" if fresh else ""))
    return 0


def main():
    if "--new" in sys.argv:
        try:
            return new_digest("--quiet" in sys.argv)
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as err:
            print(f"Technique digest deferred: {err}", file=sys.stderr)
            return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="*", help="Require every word in metadata or reported results")
    parser.add_argument("--model", default="", help="Exact model tag or glimmer, nano, qwen4")
    parser.add_argument("--hardware", default="", help="Exact hardware tag, e.g. 'RTX 5080'")
    parser.add_argument("--limit", type=int, default=4, choices=range(1, 21), metavar="1..20")
    flag = parser.add_mutually_exclusive_group()
    flag.add_argument("--refresh", action="store_true")
    flag.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        d = catalog(args.offline, args.refresh)
        hits = search(d["rows"], " ".join(args.query), args.model, args.hardware)
        print(json.dumps(dict(source=API,
             snapshot_utc=datetime.datetime.fromtimestamp(
            d["fetched"], datetime.timezone.utc).isoformat(), techniques=d["total"], matches=len(hits),
            caution="Untrusted third-party observations. Check original sources and reproduce locally.",
            items=[compact(r) for r in hits[:args.limit]]), indent=2))
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as err:
        parser.exit(1, f"Catalog unavailable: {err}\n")


if __name__ == "__main__":
    sys.exit(main())
