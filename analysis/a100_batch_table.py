"""Aggregate A100 speedup per batch size, from figures/a100/batch_sizes.csv only (no run logs needed).

    python analysis/a100_batch_table.py      # -> figures/a100/table_batch_sizes.md, batch_sizes_avg.csv

Speedups are adjusted for output length (column `adjusted`: vanilla's time for the same tokens / the run's time), as in the batch-16
table; raw_speedup is the same average of tokens/s ratios. Average = geometric mean of math and code for each seed, then mean
(min-max) over 3 seeds. Chat is left out: it has no batch 128.
"""
import collections
import csv
import math

METHODS = ["CoverSpec", "no coverage", "k only", "simple rule", "best fixed"]
x, raw, cap = collections.defaultdict(dict), collections.defaultdict(dict), {}
for r in csv.DictReader(open("figures/a100/batch_sizes.csv")):
    if r["workload"] != "chat":
        x[int(r["batch"]), r["method"], r["seed"]][r["workload"]] = float(r["adjusted"])
        raw[int(r["batch"]), r["method"], r["seed"]][r["workload"]] = float(r["speedup"])
        cap[int(r["batch"])] = int(r["max_output"]) // 1024
lines = ["| batch | max output tokens | " + " | ".join(METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
rows = []
for b in sorted(cap):
    cells = []
    for m in METHODS:
        v = [math.sqrt(x[b, m, s]["math"] * x[b, m, s]["code"]) for s in "012"]
        u = [math.sqrt(raw[b, m, s]["math"] * raw[b, m, s]["code"]) for s in "012"]
        rows.append(dict(batch=b, max_output_K=cap[b], method=m, speedup=round(sum(v) / 3, 4), min=round(min(v), 4), max=round(max(v), 4),
                         raw_speedup=round(sum(u) / 3, 4)))
        cells.append(f"{sum(v) / 3:.2f}x ({min(v):.2f}-{max(v):.2f})")
    lines.append(f"| {b} | {cap[b]}K | " + " | ".join(cells) + " |")
open("figures/a100/table_batch_sizes.md", "w").write("\n".join(lines) + "\n")
with open("figures/a100/batch_sizes_avg.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print("\n".join(lines))
