#!/usr/bin/env python3
"""Summarize repeated "itch replay --json" runs as a Markdown table (scripts/itch_ab.sh uses it).

    scripts/summarize_itch_runs.py "A=results/x-itch-ab/A-*.json" "B=results/x-itch-ab/B-*.json" [--env env.txt]

For every stage it prints the median p50 and p99 (ns) across runs, the min-max spread of p50 and,
with exactly two labels, the first/second p50 ratio (> 1 means the second is faster). Runs whose
bit-exactness checks covered fewer decisions than expected are listed under the table.
Standard library only.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys

STAGES = [
    ("parse", "parse (all messages)"),
    ("book", "book update (all messages)"),
    ("parse_book_decision", "parse + book (decision msgs)"),
    ("features", "features + normalize"),
    ("inference", "inference"),
    ("end_to_end", "end-to-end msg -> decision"),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="+", help="LABEL=GLOB")
    ap.add_argument("--env", help="text file printed above the table (machine description)")
    a = ap.parse_args()
    labels: list[str] = []
    docs: dict[str, list[tuple[str, dict]]] = {}
    for g in a.groups:
        label, _, pattern = g.partition("=")
        files = sorted(glob.glob(pattern))
        if not label or not files:
            sys.exit(f"no files for {g!r} (expected LABEL=GLOB)")
        labels.append(label)
        docs[label] = []
        for f in files:
            with open(f) as fh:
                docs[label].append((f, json.load(fh)))
    if a.env:
        with open(a.env) as fh:
            print("```\n" + fh.read().rstrip() + "\n```\n")
    for lab in labels:
        d = docs[lab][0][1]
        print(f"- {lab}: {d.get('engine_desc', d.get('engine'))}, {d['decisions']} decisions, {len(docs[lab])} runs")
    print()
    head = ["stage (ns)"]
    for lab in labels:
        head += [f"{lab} p50 (median)", f"{lab} p50 min-max", f"{lab} p99 (median)"]
    if len(labels) == 2:
        head.append(f"{labels[0]}/{labels[1]} p50")
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for key, name in STAGES:
        cells = [name]
        med = {}
        for lab in labels:
            rows = [d[key] for _, d in docs[lab] if key in d]
            if not rows:
                cells += ["-", "-", "-"]
                continue
            p50 = [r["p50_ns"] for r in rows]
            med[lab] = statistics.median(p50)
            p99 = statistics.median(r["p99_ns"] for r in rows)
            cells += [f"{med[lab]:.1f}", f"{min(p50):.1f}-{max(p50):.1f}", f"{p99:.1f}"]
        if len(labels) == 2:
            a0, b0 = (med.get(x) for x in labels)
            cells.append(f"{a0 / b0:.3f}x" if a0 and b0 else "-")
        print("| " + " | ".join(cells) + " |")
    bad = [
        f
        for lab in labels
        for f, d in docs[lab]
        if d.get("features_bitexact_checked", 0) < d["decisions"] or d.get("bitexact_checked", 0) == 0
    ]
    print("\nOne pinned core, batch 1, CPU only. Bit-exactness (engine vs scalar reference, features vs")
    print("features_reference) is checked inside every replay.")
    if bad:
        print("\n**Bit-exactness checks incomplete in:** " + ", ".join(bad))
    return 0


if __name__ == "__main__":
    sys.exit(main())
