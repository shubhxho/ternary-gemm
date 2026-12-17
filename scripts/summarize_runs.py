#!/usr/bin/env python3
"""Summarize repeated latency runs (docs/results-schema.json documents) as a Markdown table.

    scripts/summarize_runs.py "A=results/x-ab/A-*.json" "B=results/x-ab/B-*.json" [--env env.txt]
    scripts/summarize_runs.py "now=results/run-*.json" --all-paths

For every (model, path) it prints the median p50 and p99 across the runs, the min-max spread of
p50, and with exactly two labels the first/second p50 ratio (> 1 means the second is faster).
By default only the ternary engine rows are shown; --all-paths adds dense and reference rows.
Standard library only.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys


def load(groups: list[str], all_paths: bool) -> tuple[list[str], dict]:
    labels: list[str] = []
    rows: dict = {}
    for g in groups:
        label, _, pattern = g.partition("=")
        files = sorted(glob.glob(pattern))
        if not label or not files:
            sys.exit(f"no files for {g!r} (expected LABEL=GLOB)")
        labels.append(label)
        for f in files:
            with open(f) as fh:
                doc = json.load(fh)
            for r in doc["results"]:
                if r.get("p50_us") is None or (not all_paths and "ternary" not in r["path"]):
                    continue
                key = (r["model"], r["path"])
                rows.setdefault(key, {}).setdefault(label, []).append(r)
    return labels, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="+", help="LABEL=GLOB")
    ap.add_argument("--env", help="text file printed above the table (machine description)")
    ap.add_argument("--all-paths", action="store_true")
    a = ap.parse_args()
    labels, rows = load(a.groups, a.all_paths)
    if a.env:
        with open(a.env) as fh:
            print("```\n" + fh.read().rstrip() + "\n```\n")
    head = ["model", "path"]
    for lab in labels:
        head += [f"{lab} p50 (median)", f"{lab} p50 min-max", f"{lab} p99 (median)", f"{lab} runs"]
    if len(labels) == 2:
        head.append(f"{labels[0]}/{labels[1]} p50")
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for (model, path), by in rows.items():
        cells = [model, path]
        med = {}
        for lab in labels:
            rs = by.get(lab, [])
            if not rs:
                cells += ["-", "-", "-", "0"]
                continue
            p50 = [r["p50_us"] for r in rs]
            p99 = [r["p99_us"] for r in rs]
            med[lab] = statistics.median(p50)
            cells += [
                f"{med[lab]:.3f}",
                f"{min(p50):.3f}-{max(p50):.3f}",
                f"{statistics.median(p99):.2f}",
                str(len(rs)),
            ]
        if len(labels) == 2:
            a0, b0 = (med.get(x) for x in labels)
            cells.append(f"{a0 / b0:.3f}x" if a0 and b0 else "-")
        print("| " + " | ".join(cells) + " |")
    print("\nAll values in microseconds, end to end per request, batch 1, CPU only.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
